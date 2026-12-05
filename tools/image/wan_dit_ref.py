# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/image/wan_dit_ref.py - Wan 2.2's DiT (one expert of the A14B) in NumPy, the reference the image engine's
WanDit is checked against.  Written from Wan's own wan/modules/model.py (WanModel.forward and WanAttentionBlock):
the patch embedder over the 36 channels (the noisy latent's 16, the condition's 20), the time's sinusoid through
time_embedding and time_projection, each block's modulation plus e0, self-attention with q and k RMS-normed over all
channels and the 3-D RoPE in adjacent pairs, cross-attention on norm3 to the prompt padded to 512 rows (unmasked),
the GELU (tanh) MLP, and the head.  FP32, the RoPE and the sinusoid in double as Wan's.

    python tools/image/wan_dit_ref.py --probe <strata-image-wan-probe> --dir DIR [--blocks N] [--model DIT]

Makes random inputs (two contexts, as a guided step's), runs the first N blocks (0: all), writes them and the
reference's output into DIR and runs the probe on them.  The model: --model or XESTRATA_PARITY_WAN_DIT (an expert's
.safetensors, ComfyUI's scaled FP8 or BF16 / F16); without one, exits 77 (skipped).
"""
from __future__ import annotations

import argparse
import json
import mmap
import subprocess
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:   # the interpreter CMake found may lack it: skipped, not failed
    print("wan_dit_ref: skipped (no numpy)")
    sys.exit(77)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the checkout, for serve/envvars.py
from serve import envvars  # noqa: E402

EPS = 1e-6
TEXT_LEN = 512
HD = 128


def e4m3_table() -> np.ndarray:
    """The 256 F8 E4M3 values (no infinities; 0x7f and 0xff NaN), as torch.float8_e4m3fn reads them."""
    t = np.zeros(256, np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        if e == 15 and m == 7:
            v = float("nan")
        t[b] = -v if s else v
    return t


class File:
    """A safetensors file's tensors as FP32 (an FP8 matrix times its weight_scale), its prefix found by `marker`."""

    def __init__(self, path: str, marker: str = "patch_embedding.weight",
                 prefixes: tuple = ("model.diffusion_model.", "diffusion_model.", "")):
        self.f = open(path, "rb")
        n = int.from_bytes(self.f.read(8), "little")
        self.h = json.loads(self.f.read(n))
        self.base = 8 + n
        self.m = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pre = next(p for p in prefixes if p + marker in self.h)
        self.lut = e4m3_table()

    def has(self, name: str) -> bool:
        return self.pre + name in self.h

    def raw(self, name: str):
        t = self.h[self.pre + name]
        a, b = t["data_offsets"]
        return t["dtype"], t["shape"], self.m[self.base + a:self.base + b]

    def get(self, name: str) -> np.ndarray:
        dt, shape, buf = self.raw(name)
        if dt == "F8_E4M3":
            v = self.lut[np.frombuffer(buf, np.uint8)]
            stem = name[:-7] if name.endswith(".weight") else name
            for s in (".weight_scale", ".scale_weight"):
                if self.has(stem + s):
                    v = v * self.get(stem + s).reshape(-1)[0]
                    break
        elif dt == "BF16":
            v = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            v = np.frombuffer(buf, np.float16).astype(np.float32)
        elif dt == "F32":
            v = np.frombuffer(buf, np.float32).copy()
        else:
            raise ValueError(f"{name}: {dt}")
        return v.reshape(shape).astype(np.float32)


def linear(f: File, name: str, x: np.ndarray) -> np.ndarray:
    w = f.get(name + ".weight")
    return x @ w.reshape(w.shape[0], -1).T + f.get(name + ".bias")


def layer_norm(x: np.ndarray) -> np.ndarray:
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + EPS)


def rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


def rope_freqs(F: int, h: int, w: int) -> np.ndarray:
    """rope_params and rope_apply's angles [F h w][64] (complex), in double."""
    d = HD // 6

    def params(dim: int, n: int) -> np.ndarray:
        return np.outer(np.arange(n), 1.0 / 10000 ** (np.arange(0, dim, 2, dtype=np.float64) / dim))

    ft, fh, fw = params(HD - 4 * d, F), params(2 * d, h), params(2 * d, w)
    ang = np.concatenate([np.broadcast_to(ft[:, None, None, :], (F, h, w, ft.shape[1])),
                          np.broadcast_to(fh[None, :, None, :], (F, h, w, fh.shape[1])),
                          np.broadcast_to(fw[None, None, :, :], (F, h, w, fw.shape[1]))], -1)
    return np.exp(1j * ang.reshape(F * h * w, -1))


def rope(x: np.ndarray, fr: np.ndarray) -> np.ndarray:
    T, H, D = x.shape
    c = x.astype(np.float64).reshape(T, H, D // 2, 2)
    z = (c[..., 0] + 1j * c[..., 1]) * fr[:, None, :]
    return np.stack([z.real, z.imag], -1).reshape(T, H, D).astype(np.float32)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """q [Tq][H][D], k and v [Tk][H][D] -> [Tq][H D], no mask."""
    s = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(q.shape[-1])
    s = np.exp(s - s.max(-1, keepdims=True))
    s /= s.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", s, v).reshape(q.shape[0], -1)


def sinusoid(dim: int, t: float) -> np.ndarray:
    half = dim // 2
    s = t * np.power(10000.0, -np.arange(half, dtype=np.float64) / half)
    return np.concatenate([np.cos(s), np.sin(s)]).astype(np.float32)


def forward(f: File, x: np.ndarray, y: np.ndarray, ctx: list[np.ndarray], t: float, F: int, h: int, w: int,
            blocks: int) -> np.ndarray:
    T = F * h * w
    C = f.get("patch_embedding.bias").shape[0]
    H = C // HD
    e = linear(f, "time_embedding.2", silu(linear(f, "time_embedding.0", sinusoid(256, t)[None])))[0]
    e0 = linear(f, "time_projection.1", silu(e)[None]).reshape(6, C)
    ctxs = []
    for c in ctx:
        pad = np.zeros((TEXT_LEN, c.shape[1]), np.float32)
        pad[:c.shape[0]] = c
        ctxs.append(linear(f, "text_embedding.2", gelu_tanh(linear(f, "text_embedding.0", pad))))
    fr = rope_freqs(F, h, w)
    tokens = np.concatenate([x, y], 1)   # [T][144]: channel c of pixel (m, n) at c * 4 + m * 2 + n, as the conv's
    xs = [linear(f, "patch_embedding", tokens) for _ in ctxs]
    n = 0
    while f.has(f"blocks.{n}.self_attn.q.weight") and (blocks <= 0 or n < blocks):
        p = f"blocks.{n}."
        t0 = time.time()
        mod = f.get(p + "modulation").reshape(6, C) + e0
        W = {k: f.get(p + k + ".weight") for k in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                                                    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
                                                    "ffn.0", "ffn.2")}
        B = {k: f.get(p + k + ".bias") for k in W}
        V = {k: f.get(p + k) for k in ("self_attn.norm_q.weight", "self_attn.norm_k.weight", "cross_attn.norm_q.weight",
                                       "cross_attn.norm_k.weight", "norm3.weight", "norm3.bias")}

        def lin(k, a, W=W, B=B):
            return a @ W[k].T + B[k]

        for i, c in enumerate(ctxs):
            a = xs[i]
            u = layer_norm(a) * (1 + mod[1]) + mod[0]
            q = rms(lin("self_attn.q", u), V["self_attn.norm_q.weight"]).reshape(T, H, HD)
            k = rms(lin("self_attn.k", u), V["self_attn.norm_k.weight"]).reshape(T, H, HD)
            v = lin("self_attn.v", u).reshape(T, H, HD)
            a = a + lin("self_attn.o", attention(rope(q, fr), rope(k, fr), v)) * mod[2]
            u = layer_norm(a) * V["norm3.weight"] + V["norm3.bias"]
            q = rms(lin("cross_attn.q", u), V["cross_attn.norm_q.weight"]).reshape(T, H, HD)
            k = rms(lin("cross_attn.k", c), V["cross_attn.norm_k.weight"]).reshape(TEXT_LEN, H, HD)
            v = lin("cross_attn.v", c).reshape(TEXT_LEN, H, HD)
            a = a + lin("cross_attn.o", attention(q, k, v))
            u = layer_norm(a) * (1 + mod[4]) + mod[3]
            a = a + lin("ffn.2", gelu_tanh(lin("ffn.0", u))) * mod[5]
            xs[i] = a
        print(f"  block {n}: {time.time() - t0:.1f} s", flush=True)
        n += 1
    hm = f.get("head.modulation").reshape(2, C) + e
    out = []
    for a in xs:
        o = linear(f, "head.head", layer_norm(a) * (1 + hm[1]) + hm[0])   # [T][64]: (m * 2 + n) * 16 + c
        out.append(o.reshape(T, 4, 16).transpose(0, 2, 1).reshape(T, 64))   # -> c * 4 + m * 2 + n
    return np.stack(out), n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--model", default=envvars.get("PARITY_WAN_DIT") or "")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--w", type=int, default=6)
    ap.add_argument("--t", type=float, default=950.0)
    ap.add_argument("--min-cos", type=float, default=0.999)
    a = ap.parse_args()
    if not a.model:
        print("wan_dit_ref: skipped (no Wan DiT: give --model or XESTRATA_PARITY_WAN_DIT)")
        return 77
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    f = File(a.model)
    rng = np.random.default_rng(42)
    F, h, w = a.frames, a.h, a.w
    T = F * h * w
    x = rng.standard_normal((T, 64), np.float32)
    y = (rng.standard_normal((T, 80), np.float32) * 0.5).astype(np.float32)
    ctx = [(rng.standard_normal((n, 4096), np.float32) * 0.15).astype(np.float32) for n in (24, 9)]
    t0 = time.time()
    want, n = forward(f, x, y, ctx, a.t, F, h, w, a.blocks)
    print(f"wan_dit_ref: {n} blocks, T {T}, the reference in {time.time() - t0:.1f} s", flush=True)
    np.save(d / "x.npy", x)
    np.save(d / "y.npy", y)
    np.save(d / "ctx0.npy", ctx[0])
    np.save(d / "ctx1.npy", ctx[1])
    np.save(d / "shape.npy", np.array([F, h, w, round(a.t * 1000)], np.int64))
    np.save(d / "want.npy", want.astype(np.float32))
    return subprocess.call([a.probe, a.model, str(d), str(a.blocks), str(a.min_cos)])


if __name__ == "__main__":
    sys.exit(main())
