#!/usr/bin/env python3
"""Trajectory-grade variants of the two final recipes: every input is rebuilt from the speed trace (experiments.traj_source).

The reduced-input variant V3 (experiments/transfer/VARIANTS.md) keeps the CAN acceleration estimate and therefore does
not describe what a speed trace from a third party supports. The variants here train the final recipes of
experiments/final_manifest.json (GRU S9 for size, ResNet B5 for BEV vs ICE; same kwargs) on the three channels a
deployment derives from a speed trace alone, one process at a time:
  T0  derived acceleration, clean 10 Hz speed (the cost of losing the CAN acceleration)
  T1  T0 + source degradation during training (1 / 2 / 5 / 10 Hz sources, speed noise, rounding to 0.1 m/s, 1 km/h or 1 mph)
  T2  T1 + truncated windows (30 % of the training windows keep one span of 15 to 60 s)
`--epoch-mult M` multiplies the recipe's fixed epoch count (recipe id T1x2 for M = 2); `--no-dro` switches group-DRO off
(T2nd); `--arch` trains another architecture of the same recipe.
`--folds 0 1 2` trains on the internal car-model-disjoint folds without touching the test split (results and checkpoints
under <data-root>/experiments/recipe, tag foldK__task__arch__<Tk>__sSEED); without `--folds` the run uses the published
training split and writes traj__<task>__<arch>__<Tk>__s<seed> to experiments/results and experiments/ckpt, test split
included. Finished runs (results JSON present) are skipped. The degradation conditions are scored by
experiments/traj_eval.py.

Usage (GPU, sequential):
  source env.sh && nice -n 10 $CPY experiments/traj_variants.py --tasks bev_ice --variants T0 T1 T2 --folds 0 1 2
  source env.sh && nice -n 10 $CPY experiments/traj_variants.py --tasks bev_ice size --variants T1 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtt import config as C  # noqa: E402
from experiments.traj_source import CHANNELS_OUT, TrajSource  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "experiments" / "final_manifest.json"
EXP_ROOT = Path(C.DATA_ROOT) / "experiments"
TAG_PREFIX = "traj"
SPLIT_COL = "split_platform"
FINAL = {"size": ("gru", "S9"), "bev_ice": ("resnet", "B5")}          # final recipe (arch, recipe id) per task
VARIANTS = {
    "T0": dict(name="derived acceleration, clean 10 Hz", source=dict(degrade=False)),
    "T1": dict(name="+ source degradation (rate, noise, rounding)", source=dict()),
    "T2": dict(name="+ truncated windows (15 to 60 s)", source=dict(trunc_p=0.3)),
}


def manifest_entry(task: str, manifest: Path = MANIFEST, arch: str | None = None) -> dict:
    arch, recipe_id = (arch or FINAL[task][0]), FINAL[task][1]
    for e in json.loads(manifest.read_text())["entries"]:
        if e["kind"] == "window" and e["task"] == task and e["model"] == arch and e.get("recipe_id") == recipe_id and e["split_col"] == SPLIT_COL:
            return e
    raise KeyError(f"no window entry {task} / {arch} / {recipe_id} / {SPLIT_COL} in {manifest}")


def recipe_id(variant: str, epoch_mult: int = 1, no_dro: bool = False) -> str:
    return variant + ("nd" if no_dro else "") + ("" if epoch_mult == 1 else f"x{epoch_mult}")


def run_tag(task: str, variant: str, seed: int, fold: int | None = None, epoch_mult: int = 1, arch: str | None = None,
            no_dro: bool = False) -> str:
    arch = arch or FINAL[task][0]
    rid = recipe_id(variant, epoch_mult, no_dro)
    return f"fold{fold}__{task}__{arch}__{rid}__s{seed}" if fold is not None else f"{TAG_PREFIX}__{task}__{arch}__{rid}__s{seed}"


def results_dir(fold: int | None) -> Path:
    return EXP_ROOT / ("results" if fold is None else "recipe/results")


def ckpt_dir(fold: int | None) -> Path:
    return EXP_ROOT / ("ckpt" if fold is None else "recipe/ckpt")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", choices=list(FINAL), default=list(FINAL))
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["T1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="internal fold indices (no test split); omit for the final runs")
    ap.add_argument("--epoch-mult", type=int, default=1)
    ap.add_argument("--arch", default=None, help="another architecture of the same recipe in the manifest (default: the task's final one)")
    ap.add_argument("--no-dro", action="store_true", help="switch group-DRO off (recipe id suffix nd)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    folds = a.folds if a.folds else [None]
    todo = [(task, v, seed, fold) for task in a.tasks for v in a.variants for fold in folds for seed in a.seeds
            if not (results_dir(fold) / f"{run_tag(task, v, seed, fold, a.epoch_mult, a.arch, a.no_dro)}.json").exists()]
    print(f"runs to train: {len(todo)}", flush=True)
    if a.dry_run or not todo:
        for t in todo:
            print("  ", run_tag(t[0], t[1], t[2], t[3], a.epoch_mult, a.arch, a.no_dro))
        return 0
    from experiments.data import WindowData
    from experiments.train import run
    data = WindowData()
    t0 = time.time()
    for i, (task, v, seed, fold) in enumerate(todo, 1):
        e = manifest_entry(task, arch=a.arch)
        epochs = int(e["fixed_epochs"]) * a.epoch_mult
        src = TrajSource(data.channels, **VARIANTS[v]["source"])
        kw = dict(e["kwargs"])
        if a.no_dro:
            kw["dro"] = False
        res = run(task, SPLIT_COL, e["model"], seed, data=data, fold=fold, eval_test=fold is None, fixed_epochs=epochs,
                  recipe_id=recipe_id(v, a.epoch_mult, a.no_dro), channels=list(CHANNELS_OUT), source=src,
                  tag_prefix=TAG_PREFIX if fold is None else None, **kw)
        print(f"[{i}/{len(todo)}] {res['tag']} done, total {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
