"""Per-level mean and std for the U-Net wind model (docs/unet.md), from 200 random times of the training years.

    in_mean, in_std   (4, 5)   u, v, z, t at 50..250 hPa
    out_mean, out_std (2, 10)  u, v at the 10 levels of the hourly ERA5 store

    python scripts/unet_stats.py        # writes <BALLOON_STORES>/static/static.npz
"""
import numpy as np
import pandas as pd

from balloon.unet import config as C
from balloon.unet.data import Stores


def main():
    rng = np.random.default_rng(0)
    stores = Stores()
    start, end = (pd.Timestamp(x) for x in C.SPLITS["train"])
    inits = pd.date_range(start, end, freq="12h")
    states = np.stack([stores.fcn3(t, 0, 1)[0, 0] for t in inits[rng.choice(len(inits), 200, replace=False)]])
    hours = pd.date_range(start, end, freq="1h")
    winds = np.stack([stores.hourly(t, 1)[0] for t in hours[rng.choice(len(hours), 200, replace=False)]])
    stats = dict(in_mean=states.mean((0, 3, 4)), in_std=states.std((0, 3, 4)),          # lead 0 of FCN3 is ERA5
                 out_mean=winds.mean((0, 3, 4)), out_std=winds.std((0, 3, 4)))
    C.STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(C.STATS_FILE, **{name: value.astype(np.float32) for name, value in stats.items()})
    print("wrote", C.STATS_FILE)


if __name__ == "__main__":
    main()
