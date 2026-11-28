"""Wind model of docs/unet.md. It reads two 6-hourly FCN3 states and u, v at the output levels FCN3 lacks
(30, 70, 125, 175 hPa) at t = 0, and is rolled out window after window, feeding its own hour-6 winds at those
levels forward.

    output = baseline + network(input)

State    : u, v at the 8 output levels at the window start. Window 1 takes it from ERA5; later windows
           take 50, 100, 150, 200 hPa from FCN3 and the other levels from the previous window's hour-6 output.
Baseline : linear in time from the state to an end point = state + FCN3's 6 h change, the change
           interpolated in log pressure from the FCN3 levels (constant above 50 hPa).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C

_SHARED = [p for p in C.FCN_LEVELS if p in C.OUT_LEVELS]      # 50, 100, 150, 200: read from FCN3 and predicted
OUT_IDX = [C.OUT_LEVELS.index(p) for p in _SHARED]            # where they sit among the output levels
IN_IDX = [C.FCN_LEVELS.index(p) for p in _SHARED]             # ... and among the FCN3 levels
ONLY_IN = [i for i, p in enumerate(C.FCN_LEVELS) if p not in C.OUT_LEVELS]   # read, not predicted: none now
N_L, N_F = len(C.OUT_LEVELS), len(C.FCN_LEVELS)
N_IN = 2 * N_L + 2 * len(ONLY_IN) + N_F + 3 * N_F + 2 + 1    # 35: state, T(0), u v T (6), hour of day, lead
N_OUT = C.N_TAU * 2 * N_L                                     # 96


def vertical_weights(in_levels, out_levels) -> torch.Tensor:
    """(O, I) weights: output level <- input levels, linear in log p, constant outside."""
    N_FL = len(in_levels)
    lf = np.log(np.asarray(in_levels, float))
    Wv = np.zeros((len(out_levels), N_FL), np.float32)
    for i, p in enumerate(out_levels):
        lp = np.clip(np.log(p), lf[0], lf[-1])
        j = int(np.clip(np.searchsorted(lf, lp, side="right") - 1, 0, N_FL - 2))
        a = (lp - lf[j]) / (lf[j + 1] - lf[j])
        Wv[i, j], Wv[i, j + 1] = 1 - a, a
    return torch.from_numpy(Wv)


class CNBlock(nn.Module):
    """ConvNeXt block: 7x7 depthwise conv, GroupNorm(1), 1x1 -> 4c, GELU, 1x1 -> c, layer scale."""

    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.GroupNorm(1, c)
        self.pw1, self.pw2 = nn.Conv2d(c, 4 * c, 1), nn.Conv2d(4 * c, c, 1)
        self.gamma = nn.Parameter(torch.full((c, 1, 1), 1e-6))

    def forward(self, x):
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class ConvNeXtUNet(nn.Module):
    """U-Net with ConvNeXt blocks. width 64, depth 3: 64/128/256/512 channels at 208x248 -> 26x31
    (input replicate-padded to a multiple of 8), 2 blocks per encoder stage, 1 per decoder stage."""

    def __init__(self, cin: int, cout: int, width: int = 64, depth: int = 3, blocks: int = 2):
        super().__init__()
        ch = [width * 2 ** i for i in range(depth + 1)]
        self.stem = nn.Sequential(nn.Conv2d(cin, ch[0], 3, padding=1), nn.GroupNorm(1, ch[0]))
        self.enc = nn.ModuleList([nn.Sequential(*[CNBlock(c) for _ in range(blocks)]) for c in ch])
        self.down = nn.ModuleList([nn.Sequential(nn.GroupNorm(1, ch[i]), nn.Conv2d(ch[i], ch[i + 1], 2, stride=2))
                                   for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.fuse = nn.ModuleList([nn.Conv2d(2 * ch[i], ch[i], 1) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([CNBlock(ch[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(ch[0], cout, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)     # start at the baseline
        self.mult = 2 ** depth

    def forward(self, x):
        H, W = x.shape[-2:]
        x = F.pad(x, (0, (-W) % self.mult, 0, (-H) % self.mult), mode="replicate")
        h = self.stem(x)
        skips = []
        for i, enc in enumerate(self.enc):
            h = enc(h)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        for up, fuse, dec in zip(self.up, self.fuse, self.dec):
            h = dec(fuse(torch.cat([up(h), skips.pop()], 1)))
        return self.out(h)[..., :H, :W]


class WindUNet(nn.Module):
    def __init__(self, width: int = 64, depth: int = 3, out_scale: float = 5.0, stats: dict | None = None):
        """stats: from load_stats(); omit when the values come from a checkpoint."""
        super().__init__()
        self.config = dict(width=width, depth=depth, out_scale=out_scale)
        self.out_scale = out_scale
        buf = lambda k, *s: torch.zeros(*s) if stats is None else torch.as_tensor(np.asarray(stats[k]), dtype=torch.float32)
        self.register_buffer("uv_mean", buf("uv_mean", 2, N_L)[..., None, None])     # (2, 8, 1, 1) output levels
        self.register_buffer("uv_std", buf("uv_std", 2, N_L)[..., None, None])
        self.register_buffer("fuv_mean", buf("fuv_mean", 2, N_F)[..., None, None])   # (2, 4, 1, 1) FCN3 levels
        self.register_buffer("fuv_std", buf("fuv_std", 2, N_F)[..., None, None])
        self.register_buffer("t_mean", buf("t_mean", N_F)[..., None, None])          # (4, 1, 1)
        self.register_buffer("t_std", buf("t_std", N_F)[..., None, None])
        self.register_buffer("Wc", vertical_weights(C.FCN_LEVELS, C.OUT_LEVELS))     # (8, 4)
        self.register_buffer("tau", torch.tensor(C.TAUS, dtype=torch.float32) / 6.0)
        self.net = ConvNeXtUNet(N_IN, N_OUT, width, depth)

    def baseline(self, state, xa, xb):
        """state (B, 2, 8, H, W) at tau = 0; xa, xb (B, 3, 4, H, W) = u, v, T at the FCN3 levels at tau = 0 and 6.
        -> winds at tau = 1..6: (B, 6, 2, 8, H, W)."""
        change = torch.einsum("of,bvfhw->bvohw", self.Wc, xb[:, :2] - xa[:, :2])
        return state[:, None] + self.tau.view(1, -1, 1, 1, 1, 1) * change[:, None]

    def step(self, state, xa, xb, hod, lead):
        """One window. state, xa, xb as in baseline; hod, lead (B,) hours. -> (B, 6, 2, 8, H, W) m/s."""
        B = state.shape[0]
        ang = 2 * np.pi * hod.float() / 24.0
        scal = torch.stack([torch.sin(ang), torch.cos(ang), lead.float() / 48.0], 1)
        fa, fb = ((x[:, :2] - self.fuv_mean) / self.fuv_std for x in (xa, xb))
        x = torch.cat([
            ((state - self.uv_mean) / self.uv_std).flatten(1, 2),          # 16: u, v at the output levels, tau = 0
            fa[:, :, ONLY_IN].flatten(1, 2),                               # 0:  u, v at FCN3 levels that are not outputs
            (xa[:, 2] - self.t_mean) / self.t_std,                         # 4:  T, tau = 0
            fb.flatten(1, 2),                                              # 8:  u, v at the FCN3 levels, tau = 6
            (xb[:, 2] - self.t_mean) / self.t_std,                         # 4:  T, tau = 6
            scal[:, :, None, None].expand(-1, -1, C.H, C.W),               # 3
        ], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            res = self.net(x.contiguous(memory_format=torch.channels_last))
        res = res.float().view(B, C.N_TAU, 2, N_L, C.H, C.W)
        return self.baseline(state, xa, xb) + self.out_scale * res

    def rollout(self, s0, xs, hod0, n_windows: int | None = None, network: bool = True):
        """s0 (B, 2, 8, H, W): u, v at all output levels at the start (ERA5).
        xs (B, K+1, 3, 4, H, W): u, v, T at the FCN3 levels at 0, 6, .., 6K h (FCN3 or ERA5).
        hod0 (B,): start hour. network=False rolls out the baseline alone.
        -> (B, K, 6, 2, 8, H, W)."""
        K = xs.shape[1] - 1 if n_windows is None else n_windows
        state, out = s0.float(), []
        xs = xs.float()
        for k in range(K):
            if k > 0:                                   # FCN3 levels from FCN3, the other levels carried over
                state = state.clone()
                state[:, :, OUT_IDX] = xs[:, k, :2][:, :, IN_IDX]
            if network:
                lead = torch.full_like(hod0, 6.0 * k)
                pred = self.step(state, xs[:, k], xs[:, k + 1], (hod0 + 6 * k) % 24, lead)
            else:
                pred = self.baseline(state, xs[:, k], xs[:, k + 1])
            out.append(pred)
            state = pred[:, -1]
        return torch.stack(out, 1)


def load_stats() -> dict:
    """Per-level mean and std over the training years (config.STATS_FILE)."""
    d = np.load(C.STATS_FILE)                      # in_*: u, v, z, t at the 5 FCN3 levels; out_*: u, v at 10 levels
    lv = [C.STORE_LEVELS.index(p) for p in C.OUT_LEVELS]
    fl = [C.FCN3_LEVELS.index(p) for p in C.FCN_LEVELS]
    ti = C.FCN3_VARS.index("t")
    sf = [C.STORE_LEVELS.index(p) for p in C.FCN_LEVELS]
    return {"uv_mean": d["out_mean"][:, lv], "uv_std": d["out_std"][:, lv],
            "fuv_mean": d["out_mean"][:, sf], "fuv_std": d["out_std"][:, sf],
            "t_mean": d["in_mean"][ti, fl], "t_std": d["in_std"][ti, fl]}


def load_model(path, device="cpu") -> WindUNet:
    ck = torch.load(path, map_location=device, weights_only=True)
    m = WindUNet(**ck["config"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()
