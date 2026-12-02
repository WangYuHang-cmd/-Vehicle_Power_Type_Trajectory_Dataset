#!/usr/bin/env python3
"""Score trajectory-grade checkpoints under fixed source conditions (rate, speed noise, rounding, observed time).

For every checkpoint tag the windows of the chosen set are scored once per condition: the speed channel is degraded by
experiments.traj_source.TrajSource.apply_spec (a `rate`-Hz source, Gaussian speed noise in m/s, rounding step in m/s,
only the first `keep_s` seconds observed), the acceleration and the standstill flag are re-derived from it and the
window goes through the checkpoint's own pre-processing. Sets:
  --on fold   the held-out car models of the internal fold named in the tag (foldK__...; recipe checkpoints)
  --on test   the split_platform test split (test_full windows; final checkpoints)
Checkpoints without a source transform (the reduced-input variant V3, the full models) are scored as trained
(`as trained`) and, with --wrap, also with the default TrajSource in front of them, i.e. on trajectory-grade inputs.
Reported per condition: macro-F1 and accuracy at window level, drive level (mean probability per drive) and vehicle
level (all drives of a vehicle pooled), per seed and for the mean probability over the seeds of a group.
Output: <data-root>/experiments/traj/<name>.json and a table on stdout.

Usage:
  $CPY experiments/traj_eval.py --name folds_bev --on fold --tags 'fold*__bev_ice__resnet__T*__s0'
  $CPY experiments/traj_eval.py --name test_bev --on test --tags 'traj__bev_ice__resnet__T1__s*' 'transfer__bev_ice__resnet__V3__s*' --wrap
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtt import config as C  # noqa: E402
from experiments import internal_folds as IF  # noqa: E402
from experiments.data import WindowData  # noqa: E402
from experiments.regen_probs import load_checkpoint  # noqa: E402
from experiments.traj_source import KMH, SourcePrep, TrajSource  # noqa: E402
from experiments.train import NO_AMP, drive_level, metrics, predict_probs, unit_level  # noqa: E402

EXP_ROOT = Path(C.DATA_ROOT) / "experiments"
OUT_ROOT = EXP_ROOT / "traj"
SPLIT_COL = "split_platform"
CONDITIONS: list[tuple[str, dict]] = [
    ("10 Hz", {}),
    ("10 Hz, noise 0.1", {"noise": 0.1}),
    ("10 Hz, noise 0.2", {"noise": 0.2}),
    ("10 Hz, 1 km/h", {"quant": KMH}),
    ("5 Hz", {"rate": 5}),
    ("2 Hz", {"rate": 2}),
    ("2 Hz, noise 0.1", {"rate": 2, "noise": 0.1}),
    ("1 Hz", {"rate": 1}),
    ("1 Hz, 1 km/h", {"rate": 1, "quant": KMH}),
    ("1 Hz, noise 0.1", {"rate": 1, "noise": 0.1}),
    ("1 Hz, 1 km/h, noise 0.1", {"rate": 1, "quant": KMH, "noise": 0.1}),
    ("10 Hz, first 45 s", {"keep_s": 45}),
    ("10 Hz, first 30 s", {"keep_s": 30}),
    ("10 Hz, first 20 s", {"keep_s": 20}),
    ("10 Hz, first 15 s", {"keep_s": 15}),
]
PRIMARY = ("10 Hz", "10 Hz, noise 0.1", "2 Hz", "1 Hz, 1 km/h")       # the selection score is their mean drive-level macro-F1
FOLD_RE = re.compile(r"^fold(\d+)__")
SEED_RE = re.compile(r"__s(\d+)$")


def group_of(tag: str) -> str:
    """Tag without its seed: the checkpoints of one group are averaged."""
    return SEED_RE.sub("", tag)


def window_set(data: WindowData, task: str, on: str, tag: str) -> np.ndarray:
    if on == "test":
        return data.indices(task, SPLIT_COL, "test")
    m = FOLD_RE.match(tag)
    if not m:
        raise ValueError(f"--on fold needs fold checkpoints, got {tag!r}")
    folds = IF.load_folds(task)
    pool = data.mask(task, SPLIT_COL, "train") | data.mask(task, SPLIT_COL, "validation")
    _, va_m = IF.fold_window_masks(data.win, folds, int(m.group(1)), drives_df=data.drives)
    return np.flatnonzero(pool & va_m)


def levels(data: WindowData, idx: np.ndarray, probs: np.ndarray, y: np.ndarray, classes: tuple) -> dict:
    out = {"window": metrics(y, probs.argmax(1), classes), "drive": drive_level(data.win, idx, probs, y, classes),
           "vehicle": unit_level(data.win, idx, probs, y, classes, "vehicle_id")}
    return {lv: {k: m[k] for k in ("n", "macro_f1", "accuracy", "per_class_recall", "confusion")} for lv, m in out.items()}


def score(paths: list[Path], data: WindowData, on: str, device, wrap: bool, limit: int = 0, batch: int = 1024) -> dict:
    """{group: {mode: {condition: {"seeds": [levels...], "ensemble": levels, "tags": [...]}}}}"""
    groups: dict[str, list[Path]] = {}
    for p in paths:
        groups.setdefault(group_of(p.stem), []).append(p)
    res: dict = {}
    for g, ps in groups.items():
        per_mode: dict[str, dict] = {}
        for p in sorted(ps):
            model, prep, ck = load_checkpoint(p, device)
            task, classes = ck["task"], tuple(ck["classes"])
            idx = window_set(data, task, on, p.stem)
            if limit:
                idx = idx[:: max(1, len(idx) // limit)]
            y = data.labels(task, idx)
            amp = ck["model"] not in NO_AMP and device.type == "cuda"
            modes: dict[str, torch.nn.Module] = {}
            if isinstance(prep, SourcePrep):
                modes["trajectory input"] = prep
            else:
                modes["as trained"] = prep
                if wrap:
                    modes["trajectory input"] = SourcePrep(TrajSource(list(ck["channels"])).to(device), prep)
            for mode, pr in modes.items():
                conds = CONDITIONS if isinstance(pr, SourcePrep) else [("10 Hz", {})]
                for name, spec in conds:
                    if isinstance(pr, SourcePrep):
                        pr.spec = dict(spec) or None
                    probs = predict_probs(model, pr, data, idx, device, batch, amp)
                    slot = per_mode.setdefault(mode, {}).setdefault(name, {"seeds": [], "tags": [], "_p": [], "_idx": idx, "_y": y,
                                                                              "_classes": classes, "task": task})
                    if not np.array_equal(slot["_idx"], idx):
                        raise ValueError(f"group {g}: its checkpoints score different window sets")
                    slot["seeds"].append(levels(data, idx, probs, y, classes))
                    slot["tags"].append(p.stem)
                    slot["_p"].append(probs)
            print(f"scored {p.stem} ({len(idx)} windows)", flush=True)
        for mode, conds in per_mode.items():
            for name, slot in conds.items():
                slot["ensemble"] = levels(data, slot["_idx"], np.mean(slot["_p"], axis=0), slot["_y"], slot["_classes"])
                slot["n_windows"] = int(len(slot["_idx"]))
                for k in ("_p", "_idx", "_y", "_classes"):
                    del slot[k]
        res[g] = per_mode
    return res


def primary_score(conds: dict, level: str = "drive") -> float:
    vals = [conds[c]["ensemble"][level]["macro_f1"] for c in PRIMARY if c in conds]
    return float(np.mean(vals)) if len(vals) == len(PRIMARY) else float("nan")


def render(res: dict) -> str:
    lines = []
    for g, per_mode in res.items():
        for mode, conds in per_mode.items():
            n = next(iter(conds.values()))
            lines.append(f"\n## {g} [{mode}] seeds={len(n['seeds'])} windows={n['n_windows']} primary(drive F1)={100 * primary_score(conds):.1f}")
            lines.append("| condition | window F1 | drive F1 | drive acc | drive recall | vehicle F1 |")
            lines.append("|---|---|---|---|---|---|")
            for name, slot in conds.items():
                e = slot["ensemble"]
                rec = " / ".join(f"{c} {100 * v:.0f}" if v is not None else f"{c} -" for c, v in e["drive"]["per_class_recall"].items())
                lines.append(f"| {name} | {100 * e['window']['macro_f1']:.1f} | {100 * e['drive']['macro_f1']:.1f} | "
                             f"{100 * e['drive']['accuracy']:.1f} | {rec} | {100 * e['vehicle']['macro_f1']:.1f} |")
    return "\n".join(lines)


def fold_summary(res: dict) -> str:
    """Mean over the folds of each variant (groups foldK__task__arch__<variant>): primary score and the clean 10 Hz row."""
    by: dict[str, list] = {}
    for g, per_mode in res.items():
        m = FOLD_RE.match(g)
        if not m or "trajectory input" not in per_mode:
            continue
        by.setdefault(FOLD_RE.sub("", g), []).append(per_mode["trajectory input"])
    lines = ["\n## Mean over folds (trajectory input, drive-level macro-F1)", "| variant | folds | primary | " + " | ".join(PRIMARY) + " | 10 Hz, first 30 s | 10 Hz, first 15 s |",
             "|---|---|---|" + "---|" * (len(PRIMARY) + 2)]
    for v, lst in sorted(by.items()):
        def avg(cond: str) -> str:
            vals = [c[cond]["ensemble"]["drive"]["macro_f1"] for c in lst if cond in c]
            return f"{100 * np.mean(vals):.1f}" if vals else "-"
        prim = np.mean([primary_score(c) for c in lst])
        lines.append(f"| {v} | {len(lst)} | {100 * prim:.1f} | " + " | ".join(avg(c) for c in PRIMARY) + f" | {avg('10 Hz, first 30 s')} | {avg('10 Hz, first 15 s')} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output name: <data-root>/experiments/traj/<name>.json")
    ap.add_argument("--on", choices=["fold", "test"], required=True)
    ap.add_argument("--tags", nargs="+", required=True, help="checkpoint tag globs")
    ap.add_argument("--wrap", action="store_true", help="also score checkpoints without a source transform on trajectory-grade inputs")
    ap.add_argument("--limit", type=int, default=0, help="smoke: about N windows per checkpoint")
    ap.add_argument("--in-ram", action="store_true")
    a = ap.parse_args(argv)
    ckpt_dir = EXP_ROOT / ("recipe/ckpt" if a.on == "fold" else "ckpt")
    paths = sorted({p for pat in a.tags for p in ckpt_dir.glob("*.pt") if fnmatch.fnmatch(p.stem, pat)})
    if not paths:
        print("no checkpoint matches")
        return 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = WindowData(in_ram=a.in_ram)
    res = score(paths, data, a.on, device, a.wrap, limit=a.limit)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"{a.name}.json").write_text(json.dumps(dict(on=a.on, primary=list(PRIMARY), conditions=[c for c, _ in CONDITIONS], groups=res), indent=1))
    text = render(res) + (fold_summary(res) if a.on == "fold" else "")
    (OUT_ROOT / f"{a.name}.md").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
