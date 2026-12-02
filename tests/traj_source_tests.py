"""Trajectory-grade input transform (experiments.traj_source): derivation, source degradations, masks, statistics."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.data import Preprocess, channel_keep
from experiments.traj_source import CHANNELS_OUT, KMH, SourcePrep, TrajSource, boxcar, derive_accel, interp_nodes

CH = ["v_mps", "a_mps2", "steer_angle_deg", "gas_pressed", "brake_pressed", "standstill", "das_enabled", "lead_valid"]


def window(batch: int = 4, length: int = 600, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    t = np.arange(length) / 10.0
    v = np.stack([np.clip(8 + 6 * np.sin(2 * np.pi * t / (20 + 5 * i)) + rng.normal(0, 0.01, length), 0, None) for i in range(batch)])
    x = rng.normal(0, 1, (batch, length, len(CH))).astype(np.float32)
    x[:, :, 0] = v
    return torch.from_numpy(x)


def reference_accel(v: np.ndarray, hz: int = 10, w: int = 11) -> np.ndarray:
    d = np.gradient(v) * hz
    return np.convolve(np.pad(d, w // 2, mode="edge"), np.ones(w) / w, mode="valid")


def test_derivation_matches_numpy_reference():
    x = window()
    src = TrajSource(CH)
    out = src(x, train=False)
    v = x[:, :, 0].numpy().astype(np.float64)
    for i in range(len(v)):
        np.testing.assert_allclose(out[i, :, 1].numpy(), reference_accel(v[i]), atol=2e-4)
    assert src.w == 11
    assert torch.equal(out[:, :, 0], x[:, :, 0].clamp_min(0))


def test_only_the_three_speed_channels_survive():
    out = TrajSource(CH)(window(), train=False)
    kept = [CH.index(c) for c in CHANNELS_OUT]
    for j in range(len(CH)):
        assert torch.isnan(out[:, :, j]).all() == (j not in kept)
    assert set(torch.unique(out[:, :, CH.index("standstill")]).tolist()) <= {0.0, 1.0}


def test_standstill_follows_the_smoothed_speed():
    x = window(batch=1)
    x[0, :200, 0] = 0.0
    x[0, 200:, 0] = 10.0
    st = TrajSource(CH, standstill_v=0.3)(x, train=False)[0, :, CH.index("standstill")]
    assert st[:190].all() and not st[210:].any()


def test_interpolation_is_identity_at_full_rate_and_linear_between_nodes():
    v = torch.arange(600, dtype=torch.float32)[None, :] * 0.1
    assert torch.allclose(interp_nodes(v[:, 0::1], 1, 0, 600), v)
    back = interp_nodes(v[:, 3::10], 10, 3, 600)
    assert torch.allclose(back[:, 3:594], v[:, 3:594], atol=1e-4)            # a straight line survives any source rate
    assert torch.allclose(back[:, :3], v[:, 3:4].expand(-1, 3)) and torch.allclose(back[:, 594:], v[:, 593:594].expand(-1, 6))


def test_spec_is_deterministic_and_changes_the_trace():
    x = window()
    src = TrajSource(CH)
    clean = src(x, train=False)
    a = src(x, train=False, spec={"rate": 1, "noise": 0.2, "quant": KMH, "seed": 3})
    b = src(x, train=False, spec={"rate": 1, "noise": 0.2, "quant": KMH, "seed": 3})
    c = src(x, train=False, spec={"rate": 1, "noise": 0.2, "quant": KMH, "seed": 4})
    assert torch.equal(a[:, :, 0], b[:, :, 0]) and not torch.equal(a[:, :, 0], c[:, :, 0])
    assert not torch.allclose(a[:, :, 0], clean[:, :, 0])
    nodes = a[:, 0::10, 0] / KMH
    assert torch.allclose(nodes, nodes.round(), atol=1e-3)                   # the 1 Hz source samples sit on the 1 km/h grid
    assert (a[:, :, 0] >= 0).all()
    same = src(x, train=False, spec={"rate": 10})
    assert torch.equal(same[:, :, 0], clean[:, :, 0])
    with pytest.raises(ValueError):
        src(x, train=False, spec={"rate": 3})


def test_keep_s_and_training_truncation_mark_the_rest_missing():
    x = window()
    src = TrajSource(CH, trunc_p=1.0, trunc_s=(15.0, 30.0))
    out = src(x, train=False, spec={"keep_s": 20})
    assert torch.isfinite(out[:, :200, 0]).all() and torch.isnan(out[:, 200:, :]).all()
    torch.manual_seed(0)
    tr = src(x, train=True)
    n_kept = torch.isfinite(tr[:, :, 0]).sum(1)
    assert ((n_kept >= 150) & (n_kept <= 300)).all()
    for i in range(len(x)):                                                    # one contiguous span per window
        k = torch.isfinite(tr[i, :, 0]).nonzero().flatten()
        assert int(k[-1] - k[0]) + 1 == int(n_kept[i])


def test_training_degradation_stays_physical_and_varies():
    x = window(batch=64)
    src = TrajSource(CH)
    torch.manual_seed(1)
    a = src(x, train=True)
    torch.manual_seed(2)
    b = src(x, train=True)
    assert torch.isfinite(a[:, :, [0, 1, 5]]).all() and (a[:, :, 0] >= 0).all()
    assert not torch.equal(a[:, :, 0], b[:, :, 0])
    assert float((a[:, :, 0] - x[:, :, 0]).abs().mean()) < 0.5               # a degraded copy, not another trace
    plain = TrajSource(CH, degrade=False)
    assert torch.equal(plain(x, train=True)[:, :, 0], x[:, :, 0].clamp_min(0))


def test_config_round_trip_and_bad_options():
    src = TrajSource(CH, noise_max=0.1, rates=(10, 2), rate_p=(1, 1), trunc_p=0.25)
    cfg = src.config()
    again = TrajSource.from_config(CH, cfg)
    assert again.config() == cfg and cfg["kind"] == "traj" and cfg["channels"] == list(CHANNELS_OUT)
    with pytest.raises(ValueError):
        TrajSource(CH, rates=(3,), rate_p=(1,))
    with pytest.raises(ValueError):
        TrajSource(CH, nonsense=1)


class FakeData:
    def __init__(self, x: torch.Tensor):
        self.X = x.numpy().astype(np.float16)
        self.clip_lo = np.full(len(CH), -np.inf, dtype=np.float32)
        self.clip_hi = np.full(len(CH), np.inf, dtype=np.float32)


def test_adjust_stats_and_source_prep():
    x = window(batch=32)
    data = FakeData(x)
    src = TrajSource(CH)
    mean0, std0 = np.zeros(len(CH), dtype=np.float32), np.ones(len(CH), dtype=np.float32)
    mean, std = src.adjust_stats(data, np.arange(32), mean0, std0, max_windows=32, chunk=10)
    out = src(torch.from_numpy(data.X.astype(np.float32)), train=False).numpy()
    for c in CHANNELS_OUT:
        j = CH.index(c)
        sd = float(out[:, :, j].std())
        assert abs(mean[j] - out[:, :, j].mean()) < 1e-3 and abs(std[j] - (sd if sd > 1e-6 else 1.0)) < 1e-3   # constant -> 1
    untouched = [j for j, c in enumerate(CH) if c not in CHANNELS_OUT]
    assert (mean[untouched] == 0).all() and (std[untouched] == 1).all()
    keep = channel_keep(CH, list(CHANNELS_OUT))
    prep = Preprocess(mean, std, data.clip_lo, data.clip_hi, keep=keep)
    z = SourcePrep(src, prep)(torch.from_numpy(data.X.astype(np.float32)))
    assert torch.isfinite(z).all() and (z[:, :, untouched] == 0).all()
    assert abs(float(z[:, :, 0].mean())) < 0.05 and abs(float(z[:, :, 0].std()) - 1.0) < 0.05
    cut = SourcePrep(src, prep, spec={"keep_s": 30})(torch.from_numpy(data.X.astype(np.float32)))
    assert (cut[:, 300:, :] == 0).all()


def test_helpers_edge_cases():
    v = torch.ones(2, 50)
    assert torch.allclose(boxcar(v, 11), v) and torch.allclose(derive_accel(v, 10, 11), torch.zeros(2, 50))
    ramp = torch.arange(50, dtype=torch.float32)[None, :] * 0.2            # 2 m/s^2 at 10 Hz
    assert torch.allclose(derive_accel(ramp, 10, 11), torch.full((1, 50), 2.0), atol=1e-4)
    assert interp_nodes(torch.tensor([[3.0]]), 10, 0, 5).tolist() == [[3.0] * 5]
