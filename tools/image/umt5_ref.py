# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/image/umt5_ref.py - umT5-XXL's encoder in NumPy, the reference the image engine's UmT5Encoder is checked
against.  Written from Wan's own wan/modules/t5.py (T5Encoder, umt5_xxl): the embedding, then each block's RMS norm,
self-attention without the 1 / sqrt(d) scale plus the block's own relative position bias (bidirectional buckets),
RMS norm and gated MLP (GELU tanh of wi_0 times wi_1), and the final norm.  FP32.

    python tools/image/umt5_ref.py --probe <icarus-image-umt5-probe> --dir DIR [--blocks N] [--model UMT5]

Chooses token ids (a fixed draw ending in </s>), runs the first N blocks (0: all), writes them and the reference's
states into DIR and runs the probe on them.  The model: --model or XESTRATA_PARITY_UMT5 (umT5-XXL's .safetensors, HF's
T5 names, ComfyUI's scaled FP8 or BF16 / F16); without one, exits 77 (skipped).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:   # the interpreter CMake found may lack it: skipped, not failed
    print("umt5_ref: skipped (no numpy)")
    sys.exit(77)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the checkout, for serve/envvars.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import envvars  # noqa: E402
from wan_dit_ref import File, gelu_tanh  # noqa: E402

EPS = 1e-6


def bucket(i: int, j: int) -> int:
    """T5's bidirectional relative position bucket (32 buckets, max distance 128), as Wan's T5RelativeEmbedding."""
    rel = j - i
    b = 16 if rel > 0 else 0
    r = abs(rel)
    if r < 8:
        return b + r
    large = 8 + int(np.float32(math.log(r / 8) / math.log(128 / 8) * 8))
    return b + min(large, 15)


def rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def forward(f: File, ids: np.ndarray, blocks: int) -> tuple[np.ndarray, int]:
    T = len(ids)
    _, shape, buf = f.raw("shared.weight")
    emb = np.frombuffer(buf, np.float16).reshape(shape)
    x = emb[ids].astype(np.float32)
    bk = np.array([[bucket(i, j) for j in range(T)] for i in range(T)])
    n = 0
    while f.has(f"encoder.block.{n}.layer.0.SelfAttention.q.weight") and (blocks <= 0 or n < blocks):
        p = f"encoder.block.{n}.layer."
        t0 = time.time()
        u = rms(x, f.get(p + "0.layer_norm.weight"))
        q, k, v = (u @ f.get(p + f"0.SelfAttention.{m}.weight").T for m in "qkv")
        table = f.get(p + "0.SelfAttention.relative_attention_bias.weight")   # [32][heads]
        H = table.shape[1]
        D = q.shape[1] // H
        q, k, v = (a.reshape(T, H, D) for a in (q, k, v))
        s = np.einsum("ihd,jhd->hij", q, k) + table[bk].transpose(2, 0, 1)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        a = np.einsum("hij,jhd->ihd", s, v).reshape(T, H * D)
        x = x + a @ f.get(p + "0.SelfAttention.o.weight").T
        u = rms(x, f.get(p + "1.layer_norm.weight"))
        g = gelu_tanh(u @ f.get(p + "1.DenseReluDense.wi_0.weight").T) * (u @ f.get(p + "1.DenseReluDense.wi_1.weight").T)
        x = x + g @ f.get(p + "1.DenseReluDense.wo.weight").T
        print(f"  block {n}: {time.time() - t0:.1f} s", flush=True)
        n += 1
    return rms(x, f.get("encoder.final_layer_norm.weight")), n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--model", default=envvars.get("PARITY_UMT5") or "")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=150)
    ap.add_argument("--min-cos", type=float, default=0.999)
    a = ap.parse_args()
    if not a.model:
        print("umt5_ref: skipped (no umT5: give --model or XESTRATA_PARITY_UMT5)")
        return 77
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    f = File(a.model, "shared.weight")
    rng = np.random.default_rng(7)
    # ordinary pieces (past the special and byte tokens), then </s>: long enough to reach the logarithmic buckets
    ids = np.concatenate([rng.integers(300, 60000, a.tokens - 1), [1]]).astype(np.int64)
    t0 = time.time()
    want, n = forward(f, ids, a.blocks)
    print(f"umt5_ref: {n} blocks, {len(ids)} tokens, the reference in {time.time() - t0:.1f} s", flush=True)
    np.save(d / "ids.npy", ids)
    np.save(d / "want.npy", want.astype(np.float32))
    return subprocess.call([a.probe, a.model, str(d), str(a.blocks), str(a.min_cos)])


if __name__ == "__main__":
    sys.exit(main())
