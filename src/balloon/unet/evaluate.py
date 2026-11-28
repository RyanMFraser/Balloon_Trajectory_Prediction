"""Score a checkpoint by rolling it out over whole runs, against hourly ERA5.

    python -m balloon.unet.evaluate --ckpt runs/unet/s2_k8/last.pt --split test                 # FCN3 runs, 48 h
    python -m balloon.unet.evaluate --ckpt runs/unet/s2_k8/last.pt --split test --source era5   # ERA5 at the FCN3 levels

Vector RMSE (m/s) for four predictions:
    base, model        on each FCN3 member        base_em, model_em    mean of the 4 members' outputs
Writes <ckpt dir>/eval_<split>[_era5].json; "mse" is the full (window, hour, level) table of u error² + v error².
score() also returns "mse_uv", (window, hour, var, level), which scripts/evaluate_unet.py turns into the
team's per-variable scores.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from .data import Era5Seq, Fcn3Runs
from .model import load_model

METHODS = ("base", "model", "base_em", "model_em")


@torch.no_grad()
def score(model, loader, device, max_batches: int | None = None) -> dict:
    K, L = C.N_LEADS - 1, len(C.OUT_LEVELS)
    sse = {m: torch.zeros(K, C.N_TAU, 2, L, dtype=torch.float64, device=device) for m in METHODS}
    sse6 = {m: torch.zeros(K, L, dtype=torch.float64, device=device) for m in METHODS}
    n = 0
    model.eval()
    for bi, b in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        s0, xs, y, hod = (b[k].to(device, non_blocking=True) for k in ("s0", "xs", "y", "hod"))
        B, M = xs.shape[:2]
        s0, hod, xs = s0.repeat_interleave(M, 0), hod.repeat_interleave(M), xs.flatten(0, 1)
        for name, net in (("model", True), ("base", False)):
            p = model.rollout(s0, xs, hod, network=net).view(B, M, *y.shape[1:])     # (B, M, K, 6, 2, L, H, W)
            assert torch.isfinite(p).all(), name
            e = p - y[:, None]
            sse[name] += (e ** 2).mean((-1, -2)).double().mean(1).sum(0)
            sse[name + "_em"] += (e.mean(1) ** 2).mean((-1, -2)).double().sum(0)
            d = e.mean(3)                               # error of the 6 h mean wind: (B, M, K, 2, L, H, W)
            sse6[name] += (d ** 2).sum(3).mean((-1, -2)).double().mean(1).sum(0)
            sse6[name + "_em"] += (d.mean(1) ** 2).sum(2).mean((-1, -2)).double().sum(0)
        n += B
    out = {"n_runs": n}
    for name in METHODS:
        mse_uv = (sse[name] / max(n, 1)).cpu().numpy()                                # (8, 6, 2, L)
        mse = mse_uv.sum(2)                                                           # (8, 6, L), u + v
        out[name] = {
            "rmse": float(np.sqrt(mse.mean())),
            "by_window": np.sqrt(mse.mean((1, 2))).tolist(),
            "by_tau": np.sqrt(mse.mean((0, 2))).tolist(),
            "by_level": np.sqrt(mse.mean((0, 1))).tolist(),
            "by_hour": np.sqrt(mse.mean(2).ravel()).tolist(),                         # forecast hours 1..48
            "mse": mse.tolist(),
            "mse_uv": mse_uv.tolist(),
            "mean6h_mse": (sse6[name] / max(n, 1)).cpu().numpy().tolist(),            # (window, level)
        }
    return out


def plot(res: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"base": ("tab:gray", "-", "linear baseline, one member"),
             "base_em": ("tab:gray", "--", "linear baseline, mean of 4 members"),
             "model": ("tab:blue", "-", "model, one member"),
             "model_em": ("tab:blue", "--", "model, mean of 4 outputs")}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for m, (c, ls, lab) in style.items():
        ax[0].plot(range(1, 49), res[m]["by_hour"], color=c, ls=ls, label=lab)
        ax[1].plot(res[m]["by_level"], res["levels"], color=c, ls=ls, marker="o", ms=3, label=lab)
    ax[0].set(xlabel="forecast hour", ylabel="vector RMSE (m/s)", xticks=range(0, 49, 6))
    ax[1].set(xlabel="vector RMSE (m/s)", ylabel="pressure level (hPa)", yscale="log", yticks=res["levels"],
              yticklabels=res["levels"])
    ax[1].invert_yaxis(); ax[1].minorticks_off()
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=list(C.SPLITS))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--source", default="fcn3", choices=["fcn3", "era5"],
                    help="era5: 48 h roll-outs with ERA5 at the FCN3 levels (no forecast error), started every 12 h")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, device)
    if args.source == "fcn3":
        ds = Fcn3Runs(args.split, args.stride)
    else:
        ds = Era5Seq(args.split, C.N_LEADS - 1, every_h=12 * args.stride)
    loader = DataLoader(ds, batch_size=args.batch * (1 if args.source == "fcn3" else 4), num_workers=args.workers,
                        pin_memory=True)
    t0 = time.time()
    res = score(model, loader, device)
    res.update(ckpt=str(args.ckpt), split=args.split, stride=args.stride, source=args.source, config=model.config,
               levels=list(C.OUT_LEVELS), taus=list(C.TAUS))
    out = args.ckpt.parent / (f"eval_{args.split}.json" if args.source == "fcn3" else f"eval_{args.split}_era5.json")
    out.write_text(json.dumps(res, indent=1))
    if args.source == "fcn3":
        plot(res, out.with_suffix(".png"), f"{args.ckpt.parent} on FCN3 {args.split}")
    print(f"{res['n_runs']} runs in {time.time() - t0:.0f} s -> {out}")
    for m in METHODS:
        print(f"  {m:9s} RMSE {res[m]['rmse']:.3f} m/s   by window {np.round(res[m]['by_window'], 2).tolist()}")


if __name__ == "__main__":
    main()
