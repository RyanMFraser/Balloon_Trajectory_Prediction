"""Train the model on ERA5 sequences (docs/unet.md) with the per-level normalised MSE.

Stage 1, single windows from ERA5:
    python -m balloon.unet.train --out runs/unet/s1 --k 1 --seqs 16 --steps 6000
Stage 2, roll-outs of K windows from ERA5, the model's own hour-6 winds fed forward:
    python -m balloon.unet.train --out runs/unet/s2_k4 --init runs/unet/s1/last.pt --k 4 --seqs 4 --steps 1500 --lr 1e-4

Validation always rolls out FCN3 runs of the val year over 48 h. Re-running a command resumes from <out>/last.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import config as C
from .data import Era5Seq, Fcn3Runs
from .evaluate import score
from .model import N_IN, N_L, WindUNet, load_stats


def level_scale(model, device, workers: int, n_windows: int = 400) -> torch.Tensor:
    """RMSE of the baseline at each output level over hours 1..5 of single ERA5 windows (training years): (L,)."""
    loader = DataLoader(Era5Seq("train", 1), batch_size=16, shuffle=True, num_workers=workers)
    sse, n = torch.zeros(N_L, device=device), 0
    with torch.no_grad():
        for b in loader:
            s0, xs, y = (b[k].to(device) for k in ("s0", "xs", "y"))
            e = model.rollout(s0, xs[:, 0], b["hod"].to(device), network=False) - y
            sse += (e[:, :, :5] ** 2).sum(3).mean((0, 1, 2, 4, 5)); n += 1
            if n * 16 >= n_windows:
                break
    return (sse / n).sqrt()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="checkpoint to start from (weights only; its loss scale is reused)")
    ap.add_argument("--k", type=int, default=1, help="windows per roll-out")
    ap.add_argument("--seqs", type=int, default=16, help="roll-outs per step")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-stride", type=int, default=7, help="keep every n-th val init")
    ap.add_argument("--workers", type=int, default=8, help="data loader processes")
    ap.add_argument("--max-hours", type=float, default=1e9, help="stop cleanly after this long (resume later)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    model = WindUNet(args.width, stats=load_stats()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / args.steps))))
    step, best = 0, float("inf")
    last, sf = args.out / "last.pt", args.out / "loss_scale.json"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        print(f"resumed {last} at step {step}", flush=True)
    elif args.init:
        ck = torch.load(args.init, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        if not sf.exists():
            shutil.copy(args.init.parent / "loss_scale.json", sf)
        print(f"initialised from {args.init} (step {ck['step']})", flush=True)
    print(f"device {device}{' (' + torch.cuda.get_device_name(0) + ')' if device == 'cuda' else ''}", flush=True)
    print(f"{N_IN} input channels, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)

    train_ds = Era5Seq("train", args.k)
    loader = DataLoader(train_ds, batch_size=args.seqs, shuffle=True, drop_last=True, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(Fcn3Runs("val", args.val_stride), batch_size=2, num_workers=min(args.workers, 8),
                            pin_memory=True, persistent_workers=args.workers > 0)
    print(f"{len(train_ds)} training roll-outs of {train_ds[0]['y'].shape[0]} window(s) from ERA5, "
          f"{len(val_loader.dataset)} val runs", flush=True)

    # per-level error scale (m/s): estimated once in stage 1, then carried along with --init
    if not sf.exists():
        sf.write_text(json.dumps(level_scale(model, device, args.workers).tolist()))
    scale = torch.tensor(json.loads(sf.read_text()), device=device)[:, None, None]       # (L, 1, 1)
    print("loss scale per level (m/s):", [round(x, 2) for x in scale.flatten().tolist()], flush=True)

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "best": best, "config": model.config, "args": {k: str(v) for k, v in vars(args).items()}},
                   path)

    def validate():
        nonlocal best
        r = score(model, val_loader, device)
        rec = {"step": step, "val": {m: r[m]["rmse"] for m in r if m != "n_runs"},
               "val_by_window": r["model_em"]["by_window"], "hours": (time.time() - t_start) / 3600}
        with open(args.out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"step {step}: val RMSE model {r['model']['rmse']:.4f}  baseline {r['base']['rmse']:.4f}  "
              f"model mean-of-4 {r['model_em']['rmse']:.4f}  baseline mean-of-4 {r['base_em']['rmse']:.4f}  "
              f"model mean-of-4 by window {[round(x, 2) for x in r['model_em']['by_window']]}", flush=True)
        if r["model"]["rmse"] < best:
            best = r["model"]["rmse"]
            save(args.out / "best.pt")
        model.train()

    if step == 0:
        validate()
    model.train()
    run_loss, run_n, t0 = 0.0, 0, time.time()
    t_data, t_mark = 0.0, time.time()          # time spent waiting for the data loader
    done = step >= args.steps
    while not done:
        for b in loader:
            t_data += time.time() - t_mark
            s0, xs, y, hod = (b[k].to(device, non_blocking=True) for k in ("s0", "xs", "y", "hod"))
            B, M = xs.shape[:2]
            pred = model.rollout(s0.repeat_interleave(M, 0), xs.flatten(0, 1), hod.repeat_interleave(M))
            loss = (((pred.view(B, M, *y.shape[1:]) - y[:, None]) / scale) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1
            run_loss += loss.item(); run_n += 1
            if step % 100 == 0:
                dt = time.time() - t0
                print(f"step {step}/{args.steps}  loss {run_loss / run_n:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"{run_n * B * M * y.shape[1] / dt:.1f} windows/s  ({100 * t_data / dt:.0f}% waiting for data)",
                      flush=True)
                with open(args.out / "log.jsonl", "a") as f:
                    f.write(json.dumps({"step": step, "train_loss": run_loss / run_n}) + "\n")
                run_loss, run_n, t0, t_data = 0.0, 0, time.time(), 0.0
            out_of_time = (time.time() - t_start) / 3600 > args.max_hours
            if step % args.val_every == 0 or step >= args.steps:
                validate(); save(last)
                t0, t_data = time.time(), 0.0
            elif out_of_time:
                save(last)
            if step >= args.steps or out_of_time:
                done = True
                break
            t_mark = time.time()
    finished = step >= args.steps
    print("finished" if finished else f"stopped at step {step} (time limit); re-run to resume", flush=True)
    if finished:
        (args.out / "DONE").touch()


if __name__ == "__main__":
    main()
