"""Paths, grid, levels and data splits shared by every module."""
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
# Multi-year zarr stores (docs/unet.md, "Data"). Set BALLOON_STORES to where they are.
STORES = Path(os.environ.get("BALLOON_STORES", REPO / "data" / "stores"))
STATS_FILE = STORES / "static" / "static.npz"     # per-level mean and std, written by scripts/unet_stats.py

# Region: 10N..40S, 260E..320E on the 0.25 deg ERA5 grid
LAT_SLICE, LON_SLICE = slice(320, 521), slice(1040, 1281)
REGION_LAT = np.linspace(90.0, -90.0, 721)[LAT_SLICE]
REGION_LON = np.linspace(0.0, 360.0, 1440, endpoint=False)[LON_SLICE]
H, W = len(REGION_LAT), len(REGION_LON)           # 201, 241

FCN3_VARS = ("u", "v", "z", "t")                              # what the FCN3 store holds
FCN3_LEVELS = (50, 100, 150, 200, 250)                        # hPa, what the FCN3 store holds
STORE_LEVELS = (30, 50, 70, 100, 125, 150, 175, 200, 225, 250)  # hPa, what the hourly ERA5 store holds
OUT_LEVELS = (30, 50, 70, 100, 125, 150, 175, 200)            # hPa, the team's 7 target levels and 200
FCN_LEVELS = (50, 100, 150, 200)                              # FCN3 levels the model reads
TAUS = (1, 2, 3, 4, 5, 6)                                     # output hours after the window start
N_TAU = len(TAUS)
N_LEADS = 9                                                   # FCN3 leads 0, 6, .., 48 h
N_MEMBERS = 4

# Split by time. FCN3 inits are kept only if their whole 48 h run ends inside the split.
SPLITS = {
    "train": ("2016-01-01", "2019-12-31 23:00"),
    "val": ("2020-01-01", "2020-12-31 23:00"),
    "test": ("2021-01-01", "2021-12-31 23:00"),
}
