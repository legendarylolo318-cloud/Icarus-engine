# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/image/wan_video_vae_ref.py - Wan 2.1's VAE for video in NumPy, the reference the image engine's WanVideoVae is checked
against.  A line-for-line port of Wan's own wan/modules/vae2_1.py (WanVAE_.encode and .decode with their feat_cache:
the chunks, each causal convolution's kept frames, the time upsamplers' 'Rep' and the time downsamplers' kept frame),
batch 1, FP32 (the weights as the file holds them).

    python tools/image/wan_video_vae_ref.py --probe <icarus-image-wan-video-vae-probe> --dir DIR [--model VAE]

Makes a random latent [16][3][8][8] and a random 9-frame 64 x 64 video, writes the reference's decode and encode of
them into DIR and runs the probe on them.  The model: --model or XESTRATA_PARITY_WAN_VIDEO_VAE (Wan 2.1's VAE, or a Wan DiT
file that bundles it under vae.); without one, exits 77 (skipped).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:   # the interpreter CMake found may lack it: skipped, not failed
    print("wan_video_vae_ref: skipped (no numpy)")
    sys.exit(77)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the checkout, for serve/envvars.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import envvars  # noqa: E402
from wan_dit_ref import File  # noqa: E402

CACHE_T = 2
MEAN = np.array([-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
                 -0.3632, -0.1922, -0.9497, 0.2503, -0.2921], np.float32)
STD = np.array([2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
                1.6382, 1.1253, 2.8251, 1.9160], np.float32)


class W:
    """The VAE's tensors by name, FP32, each read once (its prefix found: vae. in a DiT file that bundles it)."""

    def __init__(self, path: str):
        self.f = File(path, "decoder.conv1.weight", ("vae.", ""))
        self.cache: dict = {}

    def __call__(self, name: str) -> np.ndarray:
        if name not in self.cache:
            self.cache[name] = self.f.get(name)
        return self.cache[name]

    def has(self, name: str) -> bool:
        return self.f.has(name)


def conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride=(1, 1, 1)) -> np.ndarray:
    """x [C][T][H][W] (already padded), w [O][C][kt][kh][kw]: the valid convolution."""
    Co, _, kt, kh, kw = w.shape
    st, sh, sw = stride
    T = (x.shape[1] - kt) // st + 1
    H = (x.shape[2] - kh) // sh + 1
    Wd = (x.shape[3] - kw) // sw + 1
    out = np.zeros((Co, T, H, Wd), np.float32)
    for a in range(kt):
        for c in range(kh):
            for d in range(kw):
                xs = x[:, a:a + st * T:st, c:c + sh * H:sh, d:d + sw * Wd:sw]
                out += np.tensordot(w[:, :, a, c, d], xs, axes=(1, 0))
    return out + b[:, None, None, None]


def causal(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: tuple, cache=None, stride=(1, 1, 1)) -> np.ndarray:
    """CausalConv3d: `pad` the module's (t, h, w); time padded 2t in front (the cache's frames standing for some)."""
    pt, ph, pw = pad
    front = 2 * pt
    if cache is not None and front > 0:
        x = np.concatenate([cache, x], 1)
        front -= cache.shape[1]
    x = np.pad(x, ((0, 0), (front, 0), (ph, ph), (pw, pw)))
    return conv(x, w, b, stride)


def rms(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    n = np.sqrt((x * x).sum(0, keepdims=True))
    return x / np.maximum(n, 1e-12) * np.sqrt(x.shape[0]) * g.reshape(-1, *([1] * (x.ndim - 1)))


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


def w5(a: np.ndarray) -> np.ndarray:
    return a if a.ndim == 5 else a[:, :, None]


class Model:
    def __init__(self, wt: W):
        self.w = wt

    def cconv(self, name, x, pad, cache=None, stride=(1, 1, 1)):
        return causal(x, w5(self.w(name + ".weight")), self.w(name + ".bias"), pad, cache, stride)

    # each CausalConv3d inside a feat_cache walk: cache_x from the input, the conv with the kept frames
    def cached(self, name, x, pad, fc, fi):
        idx = fi[0]
        cache_x = x[:, -CACHE_T:].copy()
        if cache_x.shape[1] < 2 and fc[idx] is not None:
            cache_x = np.concatenate([fc[idx][:, -1:], cache_x], 1)
        x = self.cconv(name, x, pad, fc[idx])
        fc[idx] = cache_x
        fi[0] += 1
        return x

    def res(self, p, x, fc, fi):
        h = self.cconv(p + "shortcut", x, (0, 0, 0)) if self.w.has(p + "shortcut.weight") else x
        y = silu(rms(x, self.w(p + "residual.0.gamma")))
        y = self.cached(p + "residual.2", y, (1, 1, 1), fc, fi)
        y = silu(rms(y, self.w(p + "residual.3.gamma")))
        y = self.cached(p + "residual.6", y, (1, 1, 1), fc, fi)
        return y + h

    def attn(self, p, x):
        C, T, H, Wd = x.shape
        out = x.copy()
        for t in range(T):
            f = x[:, t]
            n = rms(f, self.w(p + "norm.gamma"))
            qkv = np.tensordot(self.w(p + "to_qkv.weight")[:, :, 0, 0], n, axes=(1, 0)) + \
                self.w(p + "to_qkv.bias")[:, None, None]
            qkv = qkv.reshape(3 * C, -1).T   # [HW][3C]
            q, k, v = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]
            s = q @ k.T / np.sqrt(C)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            a = (s @ v).T.reshape(C, H, Wd)
            out[:, t] += np.tensordot(self.w(p + "proj.weight")[:, :, 0, 0], a, axes=(1, 0)) + \
                self.w(p + "proj.bias")[:, None, None]
        return out

    def conv2d_frames(self, name, x, stride):
        w = self.w(name + ".weight")[:, :, None]
        b = self.w(name + ".bias")
        if stride == 1:
            xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        else:
            xp = np.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)))
        return conv(xp, w, b, (1, stride, stride))

    def resample(self, p, x, mode, fc, fi):
        C, t, H, Wd = x.shape
        if mode == "upsample3d":
            idx = fi[0]
            if fc[idx] is None:
                fc[idx] = "Rep"
                fi[0] += 1
            else:
                cache_x = x[:, -CACHE_T:].copy()
                if cache_x.shape[1] < 2 and not isinstance(fc[idx], str):
                    cache_x = np.concatenate([fc[idx][:, -1:], cache_x], 1)
                if cache_x.shape[1] < 2 and isinstance(fc[idx], str):
                    cache_x = np.concatenate([np.zeros_like(cache_x), cache_x], 1)
                if isinstance(fc[idx], str):
                    x = self.cconv(p + "time_conv", x, (1, 0, 0))
                else:
                    x = self.cconv(p + "time_conv", x, (1, 0, 0), fc[idx])
                fc[idx] = cache_x
                fi[0] += 1
                x = x.reshape(2, C, t, H, Wd)
                x = np.stack([x[0], x[1]], 2).reshape(C, t * 2, H, Wd)
        if mode.startswith("upsample"):
            x = x.repeat(2, 2).repeat(2, 3)
            x = self.conv2d_frames(p + "resample.1", x, 1)
        else:
            x = self.conv2d_frames(p + "resample.1", x, 2)
        if mode == "downsample3d":
            idx = fi[0]
            if fc[idx] is None:
                fc[idx] = x.copy()
                fi[0] += 1
            else:
                cache_x = x[:, -1:].copy()
                x = self.cconv(p + "time_conv", np.concatenate([fc[idx][:, -1:], x], 1), (0, 0, 0), None, (2, 1, 1))
                fc[idx] = cache_x
                fi[0] += 1
        return x

    def stage(self, prefix, x, fc, fi, up):
        i = 0
        while True:
            p = f"{prefix}{i}."
            if self.w.has(p + "residual.2.weight"):
                x = self.res(p, x, fc, fi)
            elif self.w.has(p + "resample.1.weight"):
                time3 = self.w.has(p + "time_conv.weight")
                mode = ("upsample" if up else "downsample") + ("3d" if time3 else "2d")
                x = self.resample(p, x, mode, fc, fi)
            elif self.w.has(p + "norm.gamma"):
                x = self.attn(p, x)
            else:
                return x
            i += 1

    def decoder(self, x, fc, fi):
        x = self.cached("decoder.conv1", x, (1, 1, 1), fc, fi)
        x = self.stage("decoder.middle.", x, fc, fi, True)
        x = self.stage("decoder.upsamples.", x, fc, fi, True)
        x = silu(rms(x, self.w("decoder.head.0.gamma")))
        return self.cached("decoder.head.2", x, (1, 1, 1), fc, fi)

    def encoder(self, x, fc, fi):
        x = self.cached("encoder.conv1", x, (1, 1, 1), fc, fi)
        x = self.stage("encoder.downsamples.", x, fc, fi, False)
        x = self.stage("encoder.middle.", x, fc, fi, False)
        x = silu(rms(x, self.w("encoder.head.0.gamma")))
        return self.cached("encoder.head.2", x, (1, 1, 1), fc, fi)

    def decode(self, z):   # z [16][F][h][w], normalized
        z = z * STD[:, None, None, None] + MEAN[:, None, None, None]
        x = self.cconv("conv2", z, (0, 0, 0))
        fc = [None] * 64
        out = []
        for i in range(z.shape[1]):
            out.append(self.decoder(x[:, i:i + 1], fc, [0]))
        return np.clip(np.concatenate(out, 1), -1, 1)

    def encode(self, x):   # x [3][T][H][W], -1 .. 1
        fc = [None] * 64
        t = x.shape[1]
        outs = []
        for i in range(1 + (t - 1) // 4):
            chunk = x[:, :1] if i == 0 else x[:, 1 + 4 * (i - 1):1 + 4 * i]
            outs.append(self.encoder(chunk, fc, [0]))
        mu = self.cconv("conv1", np.concatenate(outs, 1), (0, 0, 0))[:16]
        return (mu - MEAN[:, None, None, None]) / STD[:, None, None, None]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--model", default=envvars.get("PARITY_WAN_VIDEO_VAE") or "")
    ap.add_argument("--latent", type=int, nargs=3, default=[3, 8, 8], help="F h w of the decoded latent")
    ap.add_argument("--video", type=int, nargs=3, default=[9, 64, 64], help="T H W of the encoded video")
    ap.add_argument("--min-cos", type=float, default=0.999)
    a = ap.parse_args()
    if not a.model:
        print("wan_video_vae_ref: skipped (no Wan VAE: give --model or XESTRATA_PARITY_WAN_VIDEO_VAE)")
        return 77
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    m = Model(W(a.model))
    rng = np.random.default_rng(3)
    F, h, w = a.latent
    z = rng.standard_normal((16, F, h, w)).astype(np.float32)
    T, H, Wd = a.video
    # a smooth video (random low-frequency planes, drifting): the encoder's numbers stay in a natural range
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, Wd), indexing="ij")
    vid = np.zeros((3, T, H, Wd), np.float32)
    for c in range(3):
        p = rng.standard_normal(6)
        for t in range(T):
            vid[c, t] = np.tanh(p[0] * np.sin(3 * xx + p[1] + 0.2 * t) + p[2] * np.cos(4 * yy + p[3]) + p[4] * xx * yy)
    t0 = time.time()
    dec = m.decode(z)   # [3][Fo][8h][8w]
    t1 = time.time()
    enc = m.encode(vid)   # [16][Fl][H/8][W/8]
    print(f"wan_video_vae_ref: decode {F}x{h}x{w} -> {dec.shape[1]} frames in {t1 - t0:.1f} s, encode {T}x{H}x{Wd} -> "
          f"{enc.shape[1]} latent frames in {time.time() - t1:.1f} s", flush=True)
    np.save(d / "z.npy", z)
    np.save(d / "dec.npy", dec.transpose(1, 2, 3, 0).astype(np.float32))   # [frames][H][W][3], as the engine's
    np.save(d / "video.npy", vid.transpose(1, 2, 3, 0).astype(np.float32))
    np.save(d / "enc.npy", enc.astype(np.float32))
    return subprocess.call([a.probe, a.model, str(d), str(a.min_cos)])


if __name__ == "__main__":
    sys.exit(main())
