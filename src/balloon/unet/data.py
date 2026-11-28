"""Datasets. Every item is a sequence of K consecutive 6 h windows:

    s0    (2, 8, H, W)           ERA5 u, v at the 8 output levels at the start
    xs    (M, K+1, 3, 4, H, W)   u, v, T at 50, 100, 150, 200 hPa at 0, 6, .., 6K h
    y     (K, 6, 2, 8, H, W)     hourly ERA5 u, v at the output levels, hours 1..6 of each window
    hod   start hour (UTC)

Era5Seq   : xs from ERA5 (M = 1), any 6-hourly start; used for training.
Fcn3Runs  : xs from one FCN3 run (M = 4 members, K = 8, lead 0 is ERA5); used for validation and scoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import zarr
from torch.utils.data import Dataset

from . import config as C

_OUT = [C.STORE_LEVELS.index(p) for p in C.OUT_LEVELS]        # output levels in the hourly store
_FCN_H = [C.STORE_LEVELS.index(p) for p in C.FCN_LEVELS]      # FCN3 levels in the hourly store
_FCN_F = [C.FCN3_LEVELS.index(p) for p in C.FCN_LEVELS]       # FCN3 levels in the FCN3 and z/t stores
_UVT = [C.FCN3_VARS.index(v) for v in ("u", "v", "t")]        # u, v, T out of the stored u, v, z, t
_KINDS = {"hourly": ("era5_hourly", "era5"), "zt": ("era5_zt_6h", "era5"), "fcn3": ("era5_FourCastNet3", "fcn3")}


class Stores:
    """Monthly zarr stores, opened on first use (so each DataLoader worker opens its own)."""

    def __init__(self):
        self._open = {}

    def _arr(self, kind: str, t: pd.Timestamp):
        key = (kind, t.year, t.month)
        if key not in self._open:
            folder, name = _KINDS[kind]
            self._open[key] = zarr.open_group(C.STORES / folder / f"{t:%Y-%m}.zarr", mode="r")[name]
        return self._open[key]

    def hourly(self, t0: pd.Timestamp, n: int) -> np.ndarray:
        """ERA5 u, v at the 10 stored levels for n consecutive hours from t0: (n, 2, 10, H, W)."""
        out, t, done = np.empty((n, 2, len(C.STORE_LEVELS), C.H, C.W), np.float32), t0, 0
        while done < n:
            a = self._arr("hourly", t)
            i = (t.day - 1) * 24 + t.hour
            m = min(n - done, a.shape[0] - i)
            out[done:done + m] = a[i:i + m]
            done, t = done + m, t + pd.Timedelta(hours=m)
        return out

    def fcn3(self, init: pd.Timestamp, lead0: int, n: int) -> np.ndarray:
        """FCN3 run started at init (00 or 12 UTC), n leads from index lead0: (4, n, 4, 5, H, W),
        variables u, v, z, t at 50..250 hPa."""
        return self._arr("fcn3", init)[(init.day - 1) * 2 + init.hour // 12, :, lead0:lead0 + n]

    def era5_t(self, t: pd.Timestamp) -> np.ndarray:
        """ERA5 temperature at 50..250 hPa at a 6-hourly time: (5, H, W)."""
        if t.hour in (0, 12):                                  # lead 0 of the FCN3 run is ERA5
            return self._arr("fcn3", t)[(t.day - 1) * 2 + t.hour // 12, 0, 0, C.FCN3_VARS.index("t")]
        return self._arr("zt", t)[(t.day - 1) * 2 + (t.hour == 18), 1]          # the 06/18 UTC store holds z, t


def _item(s0, xs, y, hod):
    return {"s0": torch.from_numpy(np.ascontiguousarray(s0)), "xs": torch.from_numpy(np.ascontiguousarray(xs)),
            "y": torch.from_numpy(np.ascontiguousarray(y)), "hod": torch.tensor(float(hod))}


def _targets(hours: np.ndarray) -> np.ndarray:
    """(6K, 2, 10, H, W) hourly winds from hour 1 -> (K, 6, 2, 8, H, W)."""
    return hours[:, :, _OUT].reshape(-1, C.N_TAU, 2, len(C.OUT_LEVELS), C.H, C.W)


class Era5Seq(Dataset):
    def __init__(self, split: str, k: int = 1, every_h: int = 6):
        t0, t1 = (pd.Timestamp(x) for x in C.SPLITS[split])
        self.k = k
        self.starts = pd.date_range(t0, t1 - pd.Timedelta(hours=6 * k), freq=f"{every_h}h")
        self.s = Stores()

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        t = self.starts[i]
        full = self.s.hourly(t, 6 * self.k + 1)                               # hours 0..6K, 10 levels
        xs = np.stack([np.concatenate([full[6 * j][:, _FCN_H],
                                       self.s.era5_t(t + pd.Timedelta(hours=6 * j))[None, _FCN_F]])
                       for j in range(self.k + 1)])[None]                      # (1, K+1, 3, 4, H, W)
        return _item(full[0][:, _OUT], xs, _targets(full[1:]), t.hour)


class Fcn3Runs(Dataset):
    def __init__(self, split: str | None = None, stride: int = 1, inits=None):
        """stride > 1 keeps every stride-th init (use an odd stride to keep both 00 and 12 UTC).
        inits: explicit 00/12 UTC start times, instead of a split."""
        if inits is None:
            t0, t1 = (pd.Timestamp(x) for x in C.SPLITS[split])
            inits = pd.date_range(t0, t1 - pd.Timedelta(hours=48), freq="12h")[::stride]
        self.inits = pd.DatetimeIndex(inits)
        self.s = Stores()

    def __len__(self):
        return len(self.inits)

    def __getitem__(self, i):
        t = self.inits[i]
        xs = self.s.fcn3(t, 0, C.N_LEADS)[:, :, _UVT][:, :, :, _FCN_F]         # (4, 9, 3, 4, H, W)
        full = self.s.hourly(t, 6 * (C.N_LEADS - 1) + 1)
        return _item(full[0][:, _OUT], xs, _targets(full[1:]), t.hour)
