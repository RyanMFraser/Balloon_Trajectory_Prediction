"""Score a U-Net checkpoint (docs/unet.md) on the team's windows and save it like any other run.

    python scripts/evaluate_unet.py --ckpt runs/unet/s2_k8/last.pt --split test
    python scripts/compare_runs.py --split test

The windows are the team's (balloon.data.assign_split): each init's first 6 h, where t0 is ERA5. The model is
run on each FCN3 member and the 4 outputs are averaged. Scores go to runs/<name>/scores_<split>.nc, per
(hour, var, level), so they sit in the same table as the baseline.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import DataLoader

from balloon.data import HOURS, TARGET_LEVELS, assign_split
from balloon.metrics import score_table
from balloon.unet import config as C
from balloon.unet.data import Fcn3Runs
from balloon.unet.evaluate import score
from balloon.unet.model import load_model
from balloon.runs import save_run

MONTHS = ["2020-01", "2020-07", "2021-01", "2021-07"]      # the months of data/fcn3_region


def split_inits(split, months):
    inits = []
    for month in months:
        start = pd.Timestamp(month)
        inits += list(pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="12h", inclusive="left"))
    return [t for t in inits if assign_split(t) == split]


def team_scores(result, method):
    """First window of score()'s table as the team's DataArray: MSE per (hour, var, level)."""
    first_window = np.array(result[method]["mse_uv"])[0]
    scores = xr.DataArray(first_window, dims=("hour", "var", "level"), name="mse",
                          coords={"hour": HOURS, "var": ["u", "v"], "level": list(C.OUT_LEVELS)})
    return scores.sel(level=TARGET_LEVELS)          # the model also predicts 200 hPa, which the team does not score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--name", help="run name (default: the folder above the checkpoint's)")
    parser.add_argument("--months", nargs="+", default=MONTHS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not set(TARGET_LEVELS) <= set(C.OUT_LEVELS) or list(C.TAUS) != HOURS:
        raise ValueError("the U-Net does not predict all of the team's target levels and hours")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, device)
    inits = split_inits(args.split, args.months)
    loader = DataLoader(Fcn3Runs(inits=inits), batch_size=2, num_workers=args.workers)
    result = score(model, loader, device)

    name = args.name or args.ckpt.parent.parent.name
    scores = team_scores(result, "model_em")
    save_run(name, args.split, scores, {"model": "unet", "ckpt": str(args.ckpt), "loss": "mse", **model.config})
    print(f"{name} on {args.split}, {len(inits)} windows: mse, rows = hour, columns = level (hPa)")
    print(score_table(scores).round(2).to_string())
    baseline = team_scores(result, "base_em")
    print(f"mean over hours and levels: model {float(scores.mean()):.2f}, "
          f"linear baseline from the same stores {float(baseline.mean()):.2f} (compare docs/baselines.md)")


if __name__ == "__main__":
    main()
