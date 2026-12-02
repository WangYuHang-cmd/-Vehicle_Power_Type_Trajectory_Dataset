# Trajectory-grade variants: what a speed trace alone supports

Written 1 Dec 2026. Code: `experiments/traj_source.py` (input transform), `experiments/traj_variants.py` (training),
`experiments/traj_eval.py` (scoring under source conditions); tests `tests/traj_source_tests.py`. Raw outputs:
`<data-root>/experiments/traj/*.json` and `*.md`.

## Question

The reduced-input variant V3 (`experiments/transfer/VARIANTS.md`) reads speed, the CAN acceleration estimate and the
standstill flag. A roadside sensor, a probe-vehicle feed or a connected-vehicle message has the speed only, often at a
lower rate and with rounding, and V3 loses most of its BEV recall as soon as the acceleration is a derivative of the
speed (`experiments/transfer/diag_derived_accel.md`) and on every public speed-only set. Is the powertrain (and the
size class) readable from the speed alone, and how much rate, noise and observation time does it need?

## Method

`TrajSource` replaces a raw window by three channels rebuilt from its speed: the speed clamped at 0, its derivative
(central differences, centred 1.0-s moving average) and a standstill flag (the same moving average of the speed below
0.3 m/s); every other channel is missing. The final recipes are trained unchanged on these inputs (ResNet B5 for BEV vs
ICE, 7 epochs; GRU S9 for size, 11 epochs; `experiments/final_manifest.json`):

| variant | training input |
|---|---|
| T0 | derived acceleration, the recorded 10 Hz speed |
| T1 | T0 + source degradation per window: a 10 / 5 / 2 / 1 Hz source (p = 0.4 / 0.2 / 0.2 / 0.2, random phase), Gaussian speed noise of standard deviation 0.2 u^2 m/s (u uniform), rounding to 0.1 m/s, 1 km/h or 1 mph with p = 0.3, linear interpolation back to 10 Hz |
| T2 | T1 + truncation: 30 % of the windows keep one span of 15 to 60 s, the rest is missing |

Evaluation conditions are fixed degradations of the same kind (`traj_eval.CONDITIONS`); "first N s" keeps the first N
seconds of the window and derives the channels on that span only, as a sensor that loses the vehicle would. The design
choice (variant, epoch count) was made on the three internal car-model-disjoint folds
(`experiments/INTERNAL_FOLDS.md`) with the selection score fixed beforehand: the mean drive-level macro-F1 over the
conditions 10 Hz, 10 Hz + noise 0.1 m/s, 2 Hz and 1 Hz + 1 km/h rounding. The test split was scored once, with the
chosen variant.

## Selection on the internal folds (held-out car models, seed 0, drive-level macro-F1, mean over the three folds)

| variant | selection score | 10 Hz | 10 Hz, noise 0.1 | 2 Hz | 1 Hz, 1 km/h | 10 Hz, first 30 s | 10 Hz, first 15 s |
|---|---|---|---|---|---|---|---|
| BEV vs ICE, T0 | 67.1 | 91.0 | 53.0 | 72.9 | 51.5 | 82.8 | 61.1 |
| BEV vs ICE, T1 | 87.2 | 90.8 | 88.0 | 89.7 | 80.5 | 84.4 | 70.0 |
| BEV vs ICE, T2 | 87.4 | 90.8 | 88.1 | 89.7 | 80.9 | 86.5 | 78.6 |
| BEV vs ICE, T1, twice the epochs | 86.4 | 90.0 | 86.9 | 88.7 | 79.9 | 85.3 | 73.9 |
| BEV vs ICE, T2, twice the epochs | 87.2 | 91.3 | 87.8 | 90.0 | 79.7 | 87.0 | 77.9 |
| size, GRU T1 | 26.1 | 25.9 | 25.7 | 25.8 | 26.8 | 25.5 | 25.0 |
| size, GRU T2 | 26.6 | 26.2 | 26.6 | 26.2 | 27.4 | 27.4 | 26.3 |
| size, GRU T2 without group-DRO | 28.6 | 28.3 | 28.9 | 28.3 | 28.7 | 26.1 | 24.1 |
| size, ResNet T2 without group-DRO | 32.0 | 31.7 | 32.2 | 32.5 | 31.5 | 28.1 | 25.7 |

* A model trained on the recorded speed only (T0) reads the powertrain at 10 Hz as well as the degraded-trained ones and
  collapses to chance under 0.1 m/s of speed noise or at 1 Hz: it keys on fine texture that a third-party source does
  not have. Training with the degradations (T1) removes this at no cost at 10 Hz.
* Truncation (T2) changes nothing on full windows and adds 9 points when only 15 s are observed. T1 and T2 tie on the
  selection score (87.2 / 87.4); T2 was chosen for the short observations. Doubling the epochs does not help.
* Size is not readable from the speed alone: every configuration is at or below the three-class chance level (33) on
  held-out car models, with or without group-DRO, for both architectures. The 45 drive-level macro-F1 of V3 therefore
  rested on the CAN acceleration estimate, not on the speed. No trajectory-grade size model is kept.

## Test split (41 held-out car models, 18,295 windows, 836 drives, 244 vehicles; BEV vs ICE; mean probability of seeds 0, 1, 2)

| condition | window F1 | drive F1 | drive accuracy | drive recall BEV / ICE | vehicle F1 |
|---|---|---|---|---|---|
| 10 Hz | 67.2 | 84.2 | 85.3 | 75 / 92 | 87.6 |
| 10 Hz, noise 0.1 m/s | 65.8 | 81.7 | 83.3 | 69 / 92 | 86.5 |
| 10 Hz, noise 0.2 m/s | 63.9 | 78.3 | 80.1 | 65 / 90 | 80.7 |
| 10 Hz, rounded to 1 km/h | 65.6 | 80.0 | 81.9 | 65 / 93 | 81.1 |
| 5 Hz | 66.9 | 84.2 | 85.3 | 75 / 92 | 87.6 |
| 2 Hz | 66.4 | 83.6 | 84.6 | 77 / 89 | 86.4 |
| 2 Hz, noise 0.1 m/s | 62.6 | 75.5 | 78.6 | 55 / 94 | 78.3 |
| 1 Hz | 63.7 | 79.2 | 79.7 | 82 / 78 | 83.9 |
| 1 Hz, rounded to 1 km/h | 61.8 | 77.3 | 79.4 | 63 / 90 | 80.5 |
| 1 Hz, noise 0.1 m/s | 61.1 | 74.7 | 77.6 | 56 / 92 | 78.7 |
| 1 Hz, 1 km/h, noise 0.1 m/s | 58.6 | 69.5 | 74.6 | 43 / 95 | 69.8 |
| 10 Hz, first 45 s | 65.1 | 83.6 | 84.9 | 73 / 93 | 83.3 |
| 10 Hz, first 30 s | 62.8 | 78.0 | 79.9 | 64 / 90 | 80.4 |
| 10 Hz, first 20 s | 61.0 | 76.1 | 78.3 | 61 / 90 | 77.4 |
| 10 Hz, first 15 s | 59.8 | 74.0 | 76.3 | 60 / 87 | 75.9 |

Single seeds at 10 Hz: drive F1 84.3 / 84.0 / 84.0, vehicle F1 87.1 / 88.9 / 86.1; at 1 Hz + 1 km/h: 77.1 / 77.1 / 77.3
and 79.8 / 80.4 / 80.5.

Reference on the same windows:

| model | input | drive F1 | drive recall BEV / ICE | vehicle F1 |
|---|---|---|---|---|
| V3 speed-only (two seeds) | as trained: speed + CAN acceleration + CAN standstill flag | 88.6 | 79 / 96 | 90.1 |
| V3 speed-only | trajectory-grade input, 10 Hz | 72.0 | 53 / 89 | 68.5 |
| V3 speed-only | trajectory-grade input, 1 Hz + 1 km/h | 59.6 | 35 / 85 | 57.1 |
| T2 | trajectory-grade input, 10 Hz | 84.2 | 75 / 92 | 87.6 |
| T2 | trajectory-grade input, 1 Hz + 1 km/h | 77.3 | 63 / 90 | 80.5 |

## Reading

* From the speed alone, on car models never seen in training, the powertrain decision of a drive is right about 85 times
  in 100 at 2 Hz or faster and about 79 times in 100 at 1 Hz; it misses about one BEV in four at 10 Hz and calls about
  one ICE vehicle in twelve a BEV. The internal folds were easier (91 at 10 Hz); the test figures are the ones to quote.
* The CAN acceleration estimate is worth about 4 points at drive level (88.6 against 84.2). It is not available outside
  the vehicle, so 84 is the level a speed-only deployment can expect at 10 Hz.
* Speed noise is the most damaging degradation: 0.1 m/s costs 2.5 points at 10 Hz and 8 points at 2 Hz. Rounding to
  1 km/h costs about 4 points at 10 Hz and 2 at 1 Hz.
* Observation time: 45 s is as good as a minute; below 30 s the decision loses 6 to 10 points.
* Size class cannot be read from the speed alone (see the fold table); it needs the steering channels of the full or
  the lateral variants.
