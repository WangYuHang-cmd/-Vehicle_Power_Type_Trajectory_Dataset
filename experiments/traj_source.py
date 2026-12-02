"""Trajectory-grade inputs: every input channel is rebuilt from the speed trace alone.

A roadside sensor, a probe-vehicle feed or a connected-vehicle message gives a speed over time and nothing that matches
the CAN channels of the training windows: no pedal flags, no steering, no lead, and no CAN acceleration estimate
(`a_mps2` in the tensors is the vehicle's own aEgo, which a speed trace cannot reproduce; the reduced-input variant V3
loses most of its BEV recall when the acceleration is replaced by a derivative, experiments/transfer/
diag_derived_accel.md). `TrajSource` therefore replaces a raw window (B, L, C), physical units, by the three channels a
speed trace supports and sets every other channel to NaN (the missing value 0 after experiments.data.Preprocess):

  v_mps       the speed, clamped at 0
  a_mps2      central differences of that speed, then a centred moving average of `smooth_s` seconds
  standstill  1 where the same moving average of the speed is below `standstill_v`

The same three lines are what a deployment computes from a third-party speed trace, so training and use see one
definition. With `train=True` the speed is first degraded the way a coarser source delivers it, per window:
  rate    the trace is sampled every 10 / rate samples (random phase), i.e. a `rate`-Hz source (`rates`, `rate_p`);
  noise   Gaussian noise of standard deviation noise_max * u^2 (u uniform) on the source samples;
  quant   with probability `quant_p` the source samples are rounded to one of `quant_steps` (m/s; 0.1 m/s, 1 km/h, 1 mph);
  then the 10 Hz trace is rebuilt by linear interpolation between the source samples (held outside them);
  trunc   with probability `trunc_p` only one span of `trunc_s` seconds is kept and the rest of the window is missing
          (a vehicle that a sensor follows for less than a minute).
`spec` (evaluation only) applies one fixed degradation: {"rate": Hz, "noise": m/s, "quant": m/s, "keep_s": seconds,
"seed": int}. No speed or amplitude scaling and no time reversal, as in experiments.data.Augment.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vtt import config as C

CHANNELS_OUT = ("v_mps", "a_mps2", "standstill")
KMH = 1.0 / 3.6
MPH = 0.44704
DEFAULTS = dict(smooth_s=1.0, standstill_v=0.3, rates=(10, 5, 2, 1), rate_p=(0.4, 0.2, 0.2, 0.2), noise_max=0.2, quant_p=0.3,
                quant_steps=(0.1, KMH, MPH), trunc_p=0.0, trunc_s=(15.0, 60.0), degrade=True)


def boxcar(x: torch.Tensor, w: int) -> torch.Tensor:
    """Centred moving average of w (odd) samples along the last axis of (B, L); the edges repeat the end samples."""
    if w <= 1:
        return x
    pad = w // 2
    return F.avg_pool1d(F.pad(x[:, None, :], (pad, pad), mode="replicate"), w, stride=1)[:, 0, :]


def derive_accel(v: torch.Tensor, hz: int, w: int) -> torch.Tensor:
    """d v / d t of (B, L): central differences (one-sided at the ends), then `boxcar` of w samples."""
    d = torch.empty_like(v)
    d[:, 1:-1] = (v[:, 2:] - v[:, :-2]) * (hz / 2.0)
    d[:, 0] = (v[:, 1] - v[:, 0]) * hz
    d[:, -1] = (v[:, -1] - v[:, -2]) * hz
    return boxcar(d, w)


def interp_nodes(nodes: torch.Tensor, k: int, phase: int, length: int) -> torch.Tensor:
    """Linear interpolation of source samples (B, n) taken at grid positions phase, phase + k, ... back onto the grid of
    `length` samples; positions before the first / after the last source sample hold that sample."""
    n = nodes.shape[1]
    if n < 2:
        return nodes[:, :1].expand(-1, length).clone()
    u = (torch.arange(length, device=nodes.device, dtype=torch.float32) - phase) / k
    j0 = u.floor().clamp(0, n - 2).long()
    w = (u - j0).clamp(0.0, 1.0)
    return nodes[:, j0] * (1.0 - w) + nodes[:, j0 + 1] * w


class TrajSource(nn.Module):
    """Raw window (B, L, C) -> the same shape with v_mps, a_mps2, standstill rebuilt from the speed and NaN elsewhere."""

    def __init__(self, channels: list[str], hz: int = C.NOMINAL_HZ, **kw):
        super().__init__()
        bad = sorted(set(kw) - set(DEFAULTS))
        if bad:
            raise ValueError(f"unknown TrajSource options {bad}; choose from {sorted(DEFAULTS)}")
        cfg = {**DEFAULTS, **kw}
        self.channels = list(channels)
        self.idx = {c: self.channels.index(c) for c in CHANNELS_OUT}
        self.hz = int(hz)
        self.smooth_s, self.standstill_v = float(cfg["smooth_s"]), float(cfg["standstill_v"])
        self.w = 2 * int(round(self.smooth_s * self.hz / 2.0)) + 1
        self.rates = tuple(int(r) for r in cfg["rates"])
        if any(r <= 0 or self.hz % r for r in self.rates):
            raise ValueError(f"source rates must divide {self.hz} Hz, got {self.rates}")
        p = np.asarray(cfg["rate_p"], dtype=np.float64)
        if len(p) != len(self.rates) or (p < 0).any() or p.sum() <= 0:
            raise ValueError("rate_p needs one non-negative weight per rate")
        self.register_buffer("rate_p", torch.as_tensor(p / p.sum(), dtype=torch.float32))
        self.noise_max, self.quant_p = float(cfg["noise_max"]), float(cfg["quant_p"])
        self.register_buffer("quant_steps", torch.as_tensor([float(q) for q in cfg["quant_steps"]], dtype=torch.float32))
        self.trunc_p = float(cfg["trunc_p"])
        self.trunc_s = (float(cfg["trunc_s"][0]), float(cfg["trunc_s"][1]))
        self.degrade_on = bool(cfg["degrade"])

    # ------------------------------------------------------------------ configuration (stored in the checkpoint)
    def config(self) -> dict:
        return dict(kind="traj", hz=self.hz, smooth_s=self.smooth_s, standstill_v=self.standstill_v, rates=list(self.rates),
                    rate_p=[float(x) for x in self.rate_p.tolist()], noise_max=self.noise_max, quant_p=self.quant_p,
                    quant_steps=[float(x) for x in self.quant_steps.tolist()], trunc_p=self.trunc_p, trunc_s=list(self.trunc_s),
                    degrade=self.degrade_on, channels=list(CHANNELS_OUT))

    @classmethod
    def from_config(cls, channels: list[str], cfg: dict) -> "TrajSource":
        kw = {k: cfg[k] for k in DEFAULTS if k in cfg}
        return cls(channels, hz=int(cfg.get("hz", C.NOMINAL_HZ)), **kw)

    # ------------------------------------------------------------------ degradations
    def _source(self, v: torch.Tensor, k: int, phase: int, sigma: torch.Tensor, quant: torch.Tensor,
                gen: torch.Generator | None = None) -> torch.Tensor:
        """One source rate for the rows of v: sample, add noise, round, clamp at 0, interpolate back."""
        nodes = v[:, phase::k]
        noise = torch.randn(nodes.shape, device=v.device, generator=gen) if gen is not None else torch.randn_like(nodes)
        nodes = nodes + sigma[:, None] * noise
        q = quant[:, None]
        nodes = torch.where(q > 0, torch.round(nodes / q.clamp_min(1e-6)) * q, nodes).clamp_min(0.0)
        return interp_nodes(nodes, k, phase, v.shape[1])

    def degrade(self, v: torch.Tensor) -> torch.Tensor:
        B = v.shape[0]
        dev = v.device
        ridx = torch.multinomial(self.rate_p, B, replacement=True)
        sigma = self.noise_max * torch.rand(B, device=dev) ** 2
        qsel = self.quant_steps[torch.randint(len(self.quant_steps), (B,), device=dev)]
        quant = torch.where(torch.rand(B, device=dev) < self.quant_p, qsel, torch.zeros((), device=dev))
        out = torch.empty_like(v)
        for i, rate in enumerate(self.rates):
            sel = torch.nonzero(ridx == i).flatten()
            if not len(sel):
                continue
            k = self.hz // rate
            phase = int(torch.randint(k, (1,)).item())
            out[sel] = self._source(v[sel], k, phase, sigma[sel], quant[sel])
        return out

    def apply_spec(self, v: torch.Tensor, spec: dict) -> torch.Tensor:
        rate = int(spec.get("rate", self.hz))
        if rate <= 0 or self.hz % rate:
            raise ValueError(f"spec rate must divide {self.hz} Hz, got {rate}")
        B = v.shape[0]
        gen = torch.Generator(device=v.device)
        gen.manual_seed(int(spec.get("seed", 0)))
        sigma = torch.full((B,), float(spec.get("noise", 0.0)), device=v.device)
        quant = torch.full((B,), float(spec.get("quant", 0.0)), device=v.device)
        if rate == self.hz and not float(spec.get("noise", 0.0)) and not float(spec.get("quant", 0.0)):
            return v
        return self._source(v, self.hz // rate, int(spec.get("phase", 0)), sigma, quant, gen)

    # ------------------------------------------------------------------ transform
    def forward(self, x: torch.Tensor, train: bool = False, spec: dict | None = None) -> torch.Tensor:
        B, L, _ = x.shape
        v = x[:, :, self.idx["v_mps"]].float().clamp_min(0.0)
        if train and self.degrade_on:
            v = self.degrade(v)
        elif spec:
            v = self.apply_spec(v, spec)
        out = torch.full(x.shape, float("nan"), device=x.device, dtype=torch.float32)
        if not train and spec and spec.get("keep_s"):              # a vehicle observed for keep_s seconds: derive on that span only
            n = max(2, min(L, int(round(float(spec["keep_s"]) * self.hz))))
            head = v[:, :n]
            out[:, :n, self.idx["v_mps"]] = head
            out[:, :n, self.idx["a_mps2"]] = derive_accel(head, self.hz, self.w)
            out[:, :n, self.idx["standstill"]] = (boxcar(head, self.w) < self.standstill_v).float()
            return out
        out[:, :, self.idx["v_mps"]] = v
        out[:, :, self.idx["a_mps2"]] = derive_accel(v, self.hz, self.w)
        out[:, :, self.idx["standstill"]] = (boxcar(v, self.w) < self.standstill_v).float()
        keep = None
        if train and self.trunc_p > 0:
            lo = max(1, int(round(self.trunc_s[0] * self.hz)))
            hi = min(L, max(lo, int(round(self.trunc_s[1] * self.hz))))
            length = torch.randint(lo, hi + 1, (B,), device=x.device)
            start = (torch.rand(B, device=x.device) * (L - length + 1).float()).long()
            t = torch.arange(L, device=x.device)[None, :]
            active = torch.rand(B, device=x.device) < self.trunc_p
            keep = ((t >= start[:, None]) & (t < (start + length)[:, None])) | ~active[:, None]
        if keep is not None:
            out = out.masked_fill(~keep[:, :, None], float("nan"))
        return out

    # ------------------------------------------------------------------ normalisation
    @torch.no_grad()
    def adjust_stats(self, data, idx: np.ndarray, mean: np.ndarray, std: np.ndarray, seed: int = 0, max_windows: int = 20000,
                     chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
        """Mean / std of the three rebuilt channels (clean 10 Hz derivation, after the clip bounds of `data`) on a random
        subset of `idx`; the other channels keep the given statistics (they are masked anyway)."""
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(idx, size=min(max_windows, len(idx)), replace=False))
        cols = [self.idx[c] for c in CHANNELS_OUT]
        s1 = np.zeros(len(cols))
        s2 = np.zeros(len(cols))
        n = 0
        cpu = TrajSource.from_config(self.channels, self.config())
        for i in range(0, len(sel), chunk):
            x = torch.from_numpy(np.asarray(data.X[sel[i:i + chunk]], dtype=np.float32))
            y = cpu(x, train=False)[:, :, cols].numpy().astype(np.float64)
            y = np.clip(y, data.clip_lo[cols], data.clip_hi[cols])
            s1 += y.sum(axis=(0, 1))
            s2 += (y * y).sum(axis=(0, 1))
            n += y.shape[0] * y.shape[1]
        mu = s1 / max(1, n)
        sd = np.sqrt(np.maximum(s2 / max(1, n) - mu * mu, 0.0))
        mean, std = np.array(mean, dtype=np.float32, copy=True), np.array(std, dtype=np.float32, copy=True)
        for j, c in enumerate(cols):
            mean[c] = mu[j]
            std[c] = sd[j] if sd[j] > 1e-6 else 1.0
        return mean, std


class SourcePrep(nn.Module):
    """The source transform (evaluation mode, optional fixed `spec`) followed by the pre-processing: a drop-in for the
    `prep` argument of experiments.train.predict / predict_probs."""

    def __init__(self, source: nn.Module, prep: nn.Module, spec: dict | None = None):
        super().__init__()
        self.source, self.prep, self.spec = source, prep, (dict(spec) if spec else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prep(self.source(x, train=False, spec=self.spec))
