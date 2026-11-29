# U-Net wind model

The model turns two 6-hourly FourCastNet 3 (FCN3) states into hourly winds at the levels the balloons
fly at. It is deterministic: the probabilistic part is set aside for now.

**Main idea:** at t = 0 the model also reads the winds at 30, 70, 125 and 175 hPa, the target levels FCN3
does not provide. In the first window of a forecast they come from ERA5; in later windows they are the
model's own prediction from the previous window. These levels hold most of the baseline's error
(`docs/baselines.md`).

It differs from the framing (`docs/inputs_outputs.md`) in four ways:

- **Whole field, not patches.** The network is convolutional and runs on the full 201 × 241 region.
- **Each FCN3 member separately.** The 4 outputs are averaged, not the 4 inputs.
- **All 8 windows of a run, not only the first.** Windows 2–8 start from an FCN3 state.
- **One more output level.** 200 hPa is predicted next to the 7 target levels; the team scores leave it out.

## Levels

| Set | Levels (hPa) |
|---|---|
| Output levels | 30, 50, 70, 100, 125, 150, 175, 200 |
| FCN3 levels (subset of the above) | 50, 100, 150, 200 |
| Extra levels (not in FCN3) | 30, 70, 125, 175 |

The team's 7 target levels are 30–175 hPa; 200 hPa is predicted as well.

## Input

| At | Variable | Levels | Source |
|---|---|---|---|
| t = 0 | u, v | FCN3 levels | ERA5 in window 1 (FCN3 lead 0 is ERA5); FCN3 in later windows |
| t = 0 | u, v | extra levels | ERA5 in window 1; the model's hour-6 output of the previous window in later windows |
| t = 0 | temperature | FCN3 levels | same source as u, v at the FCN3 levels |
| t = 6 | u, v, temperature | FCN3 levels | FCN3 |
| — | hour of day | — | sin and cos of the start hour (UTC), constant over the map |
| — | forecast lead | — | lead of t = 0 in hours / 48, constant over the map |

    t = 0: 2 × 8 + 4 = 20    t = 6: 3 × 4 = 12    hour of day: 2    lead: 1    total: 35 channels

The lead channel tells the network how old the extra-level winds are: a fresh analysis in window 1, its
own roll-out by window 8. Winds at these levels change by about 4.5 m/s in 6 hours, so an old state
should be trusted less.

## Output

| Item | Value |
|---|---|
| Times | t = 1, 2, 3, 4, 5, 6 h |
| Levels (hPa) | 30, 50, 70, 100, 125, 150, 175, 200 |
| Variables | u, v |

    6 times × 8 levels × 2 variables = 96 channels

The hour-6 output at 30, 70, 125 and 175 hPa becomes the t = 0 input of the next window.

## Baseline

u and v, linear in time between t = 0 and t = 6. The t = 6 endpoint is:

- **FCN3 levels:** the FCN3 value.
- **Extra levels:** the t = 0 value plus FCN3's 6-hour change, interpolated in log-pressure from the
  FCN3 levels (the 50 hPa change is used unchanged at 30 hPa; 175 hPa lies between 150 and 200).

In the first window this is `balloon.baselines.linear_interpolation`. In later windows it rolls out the
same way, feeding its own hour-6 value forward.

## Model

    output = baseline + network(input)

- **Network:** ConvNeXt U-Net, about 8 M parameters. The last layer is zero-initialised, so training
  starts exactly at the baseline.
- **Loss:** per-level normalised MSE. Each level's error is divided by the baseline's RMSE at that level
  before squaring. Without this the 30 hPa error dominates the loss.

## Training

| Stage | Windows | t = 0 extra levels | Endpoints | Purpose |
|---|---|---|---|---|
| 1 | single | ERA5 | ERA5 at t = 0 and t = 6 | learn the 6-hour evolution from a true state |
| 2 | roll-out of K consecutive windows | model output fed back | ERA5 | learn to use, and to distrust, its own state |

- **Stage 2:** gradients flow through the fed-back state. Start with K = 2 and raise it towards 8.
- **Lead channel in stages 1 and 2:** the window index within the roll-out × 6 h.

## Evaluation

- **Data:** FCN3 runs of 2020 (validation) and 2021 (test), all 8 windows rolled out in sequence,
  each of the 4 members separately. Truth is hourly ERA5.
- **Metric:** vector RMSE in m/s, for one member and for the mean of the 4 outputs.
- **Report by window.** The gain should be largest in window 1 and shrink as the state ages; an overall
  average would hide that.

## Result

Trained once (`runs/unet`, script `scripts/train_unet.sh`): stage 1 for 6,000 steps, then stage 2 with roll-outs
of 2, 4 and 8 windows for 1,500 steps each. 2021 test year, 726 FCN3 runs rolled out over 48 h.
Vector RMSE in m/s, mean of the 4 members, all 8 levels.

| Window | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | All |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 2.83 | 4.62 | 5.20 | 5.36 | 5.67 | 6.08 | 6.25 | 6.27 | 5.39 |
| Model after stage 1 | 1.61 | 2.63 | 3.17 | 3.56 | 3.85 | 4.12 | 4.35 | 4.59 | 3.60 |
| Model after stage 2 | 1.65 | 2.58 | 3.07 | 3.42 | 3.68 | 3.92 | 4.11 | 4.31 | 3.44 |

By level, all windows:

| Level (hPa) | 30 | 50 | 70 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|
| Baseline | 7.63 | 3.19 | 7.89 | 3.26 | 6.39 | 3.61 | 4.98 | 3.57 |
| Model after stage 2 | 3.51 | 3.16 | 3.28 | 3.22 | 3.54 | 3.59 | 3.67 | 3.53 |

- The whole gain is at the extra levels, which end up about as accurate as the FCN3 levels. At 50, 100,
  150 and 200 hPa the model does not improve on FCN3.
- Roll-out training (stage 2) matters from window 3 on: 4.59 → 4.31 m/s in window 8, at a cost of
  0.04 m/s in window 1.
- On the team's 7 target levels alone the score is 3.43 (baseline 5.61).
- With one FCN3 member the model scores 4.10 (baseline 5.85). With ERA5 instead of FCN3 at the 6-hourly
  points it scores 2.10, so most of the remaining error is forecast error.

### On the team's windows

First window of each init, MSE in m²/s² averaged over u and v (`scripts/evaluate_unet.py`), so the numbers
sit next to `docs/baselines.md`: the team's 7 target levels, without 200 hPa. Test is January and July 2021
(124 windows).

| hour \ hPa | 30 | 50 | 70 | 100 | 125 | 150 | 175 | all |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.62 | 0.31 | 0.46 | 0.26 | 0.38 | 0.29 | 0.39 | 0.39 |
| 2 | 1.49 | 0.68 | 1.11 | 0.61 | 0.84 | 0.71 | 0.90 | 0.91 |
| 3 | 2.07 | 0.98 | 1.56 | 0.87 | 1.20 | 1.03 | 1.31 | 1.29 |
| 4 | 2.36 | 1.30 | 1.84 | 1.10 | 1.49 | 1.27 | 1.65 | 1.57 |
| 5 | 2.57 | 1.59 | 2.06 | 1.26 | 1.74 | 1.42 | 1.96 | 1.80 |
| 6 | 2.92 | 1.88 | 2.35 | 1.48 | 2.12 | 1.67 | 2.39 | 2.12 |

| Mean over hours and levels | Baseline | Model |
|---|---|---|
| Test | 4.28 | 1.35 |
| Validation (2020, days 26–31) | 4.41 | 1.41 |

The baseline column was recomputed from the zarr stores and equals `docs/baselines.md` on both splits, so the
two data sources agree.

## Risks

- **The error grows with lead.** It is 1.65 m/s in window 1 and 4.31 m/s in window 8; forecasts longer
  than 48 h are untested.
- **Error feedback.** A bad state at one window is the input of the next. Stage 2 and the lead channel
  are there to limit this.
- **Real-time use.** ERA5 is published about five days late, so a live system would need another
  analysis at t = 0. This does not affect the course project.

## Data

The team's files in `data/fcn3_region` cover four months and are enough to score the model, but not to
train it. Training uses multi-year zarr stores, one per month, in the folder `BALLOON_STORES` (default
`data/stores`):

| Store | Content |
|---|---|
| `era5_hourly` | hourly ERA5 u, v at 10 levels, 30–250 hPa (truth, and training inputs) |
| `era5_zt_6h` | ERA5 z, temperature at 06 and 18 UTC |
| `era5_FourCastNet3` | FCN3 runs from 00 and 12 UTC: 4 members, leads 0–48 h, u, v, z, t at 5 levels |
| `static/static.npz` | per-level mean and std (`scripts/unet_stats.py`) |

| Split | Years | Inputs at the 6-hourly points |
|---|---|---|
| Train | 2016–2019 | ERA5 |
| Validation | 2020 | FCN3 |
| Test | 2021 | FCN3 |

2016 is inside FCN3's training period, which the team allows for training. No 2020 or 2021 data is used
for training, so the team's validation and test windows are all unseen.

## Code and how to run

| Path | Content |
|---|---|
| `src/balloon/unet/config.py` | region, levels, splits, store location |
| `src/balloon/unet/data.py` | stores and datasets (ERA5 sequences, FCN3 runs) |
| `src/balloon/unet/model.py` | baseline, ConvNeXt U-Net, roll-out |
| `src/balloon/unet/train.py` | training |
| `src/balloon/unet/evaluate.py` | scoring 48 h roll-outs, vector RMSE by window, hour and level |
| `scripts/evaluate_unet.py` | scores on the team's windows, saved with `balloon.runs.save_run` |
| `scripts/train_unet.sh` | all training stages, then both scorings |
| `scripts/unet_stats.py` | per-level mean and std for the stores |

```bash
pip install -e .[unet]                                   # adds torch and zarr
export BALLOON_STORES=/path/to/stores

# score the trained model on the team's test windows, then compare with the baseline
python scripts/evaluate_unet.py --ckpt runs/unet/s2_k8/last.pt --split test
python scripts/compare_runs.py --split test

# 48 h roll-outs over all FCN3 runs of 2021
python -m balloon.unet.evaluate --ckpt runs/unet/s2_k8/last.pt --split test

# train from scratch (one GPU, about 3 hours on an H100)
bash scripts/train_unet.sh unet
```

The checkpoint (96 MB) is not in git; `runs/` is ignored. Download it from
[Google Drive](https://drive.google.com/file/d/1ln0AzUcK6WXxxrmtkFCEjeo5TI2bIZx5/view?usp=sharing) and save it as
`runs/unet/s2_k8/last.pt`.
