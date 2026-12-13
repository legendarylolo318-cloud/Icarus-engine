#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""How far a GGUF's expert weights could be packed without loss, and how fast a decoder would have to be to pay.

    python tools/weight_entropy.py MODEL.gguf                      # IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 and BF16 experts
    python tools/weight_entropy.py MODEL.gguf --types Q5_K,Q6_K --json out.json
    python tools/weight_entropy.py MODEL.gguf --speeds --link PCIe=46.2   # also RAM, the drive and the break-even

It reads the file only; no engine, no GPU.  A format's values are taken out of their bit fields first (a Q5_K weight is
a 5-bit code from two fields), and each field of a block is counted alone: the codes, the 6-bit or 8-bit scales and
mins of the sub-blocks, the FP16 super-block scales.

Per format:
- entropy: the codes' Shannon entropy with one table a tensor, and one an expert; the bound of every coder
  without context.
- context: the codes' entropy given the weight before, the weight above, or their sub-block's scale (every 16th expert),
  less what chance alone would give.
- bitmap: ZipServ's TCA-TBE (arXiv 2603.17435) on 64-weight tiles: k 64-bit maps hold a k-bit codeword a weight, the
  2^k - 1 most frequent codes have one, the others follow whole.  The best k; `two classes` is one map (common or not)
  with shorter codes for the common ones.  The tiles' offsets and padding are left out, in the format's favor.
- dtANS: MINE's (arXiv 2611.09424): a table of 4096 slots a tensor, at most 255 a symbol (no symbol under 4 bits),
  codes of 4 bits in pairs, and 48 bits a row for its state.
- rANS: a real coder (12-bit frequencies an expert, 64 interleaved streams), its tables, states and words counted and
  decoded again, on a few experts.

Ratios are of the whole tensor: original bytes over coded bytes, the scales coded at their entropy where that helps.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import mmap
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402

CODE_BITS = {"IQ4_XS": 4, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_0": 8, "BF16": 8}
# BF16's code is its exponent; sign and mantissa stay raw
RAW_BITS = {"BF16": 8, "IQ4_XS": 48 / 256}                           # a weight, uncounted: IQ4_XS's sub-block scales
TABLE = 4096
CONTEXT_EVERY = 16


# ---- the formats' fields


def _k_scales(s: np.ndarray) -> np.ndarray:
    """Q4_K's and Q5_K's twelve bytes: the eight 6-bit scales, then the eight mins (ggml's get_scale_min_k4)."""
    sc = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], axis=1)
    mn = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], axis=1)
    return np.concatenate([sc, mn], axis=1)


def unpack(kind: str, raw: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None]:
    """The codes in the weights' order, the side fields, and each code's sub-block scale (None: the format has none)."""
    size, width = BLOCK_GEOMETRY[kind]
    b = raw.reshape(-1, width)
    n = len(b)
    if kind == "BF16":
        v = raw.view("<u2")
        return ((v >> 7) & 0xFF).astype(np.uint8), {}, None
    if kind == "Q8_0":
        return b[:, 2:].reshape(-1), {"d": b[:, 0:2].copy().view("<u2").reshape(-1)}, None
    if kind == "IQ4_XS":
        q = b[:, 8:]
        return np.stack([q & 15, q >> 4], axis=2).reshape(-1), {"d": b[:, 0:2].copy().view("<u2").reshape(-1)}, None
    if kind in ("Q4_K", "Q5_K"):
        side = {"d": b[:, 0:2].copy().view("<u2").reshape(-1), "dmin": b[:, 2:4].copy().view("<u2").reshape(-1)}
        scales = _k_scales(b[:, 4:16])
        side["scales"], side["mins"] = scales[:, :8].reshape(-1), scales[:, 8:].reshape(-1)
        q = b[:, width - 128:].reshape(n, 4, 32)
        code = np.stack([q & 15, q >> 4], axis=2)                    # [block, 64 weights, half, 32]
        if kind == "Q5_K":
            h = b[:, 16:48]
            for j in range(4):
                for half in range(2):
                    code[:, j, half] |= ((h >> (2 * j + half)) & 1) << 4
        return code.reshape(-1), side, np.repeat(side["scales"], 32)
    if kind == "Q6_K":
        lo, hi = b[:, 0:128].reshape(n, 2, 2, 32), b[:, 128:192].reshape(n, 2, 1, 32)
        code = np.empty((n, 2, 4, 32), np.uint8)
        for j in range(4):
            code[:, :, j] = ((lo[:, :, j & 1] >> (4 * (j >> 1))) & 15) | (((hi[:, :, 0] >> (2 * j)) & 3) << 4)
        scales = b[:, 192:208].reshape(-1)
        side = {"d": b[:, 208:210].copy().view("<u2").reshape(-1), "scales": scales}
        return code.reshape(-1), side, np.repeat(scales, 16)
    raise ValueError(f"{kind}: its codes are not known here ({size} weights a block)")


# ---- counts to bits


def entropy(hist: np.ndarray) -> float:
    """Bits a symbol."""
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-(p * np.log2(p)).sum())


def conditional_gain(joint: np.ndarray) -> float:
    """What knowing the context (the rows) saves, bits a symbol, less the bias of so many cells (Miller-Madow)."""
    n = joint.sum()
    if n == 0:
        return 0.0
    rows, cols = joint.sum(1), joint.sum(0)
    mutual = entropy(rows) + entropy(cols) - entropy(joint.reshape(-1))
    cells, r, c = np.count_nonzero(joint), np.count_nonzero(rows), np.count_nonzero(cols)
    return max(0.0, mutual - float(cells - r - c + 1) / (2 * n * np.log(2)))


def bitmap_bits(hist: np.ndarray, bits: int) -> tuple[float, int]:
    """TCA-TBE's bits a code and its k: k maps, and the whole code for the weights no codeword stands for."""
    p = np.sort(hist)[::-1] / hist.sum()
    options = [(k + bits * float(p[2 ** k - 1:].sum()), k) for k in range(1, bits)]
    return min(options)


def two_class_bits(hist: np.ndarray, bits: int) -> tuple[float, int]:
    """One map: the 2^m most frequent codes in m bits, the others whole."""
    p = np.sort(hist)[::-1] / hist.sum()
    options = []
    for m in range(bits):
        hit = float(p[:2 ** m].sum())
        options.append((1 + m * hit + bits * (1 - hit), m))
    return min(options)


def slots(hist: np.ndarray, table: int = TABLE, most: int = TABLE) -> np.ndarray:
    """The table's slots: each symbol that occurs at least one, `most` at most, the rest where a slot saves the most."""
    f = np.zeros(len(hist), np.int64)
    used = hist > 0
    if np.count_nonzero(used) > table:
        raise ValueError("more symbols than slots")
    f[used] = np.clip((hist[used] / hist.sum() * table).astype(np.int64), 1, most)
    while f.sum() > table:
        loss = np.where(f > 1, hist * np.log2(np.maximum(f, 1) / np.maximum(f - 1, 1)), np.inf)
        f[int(np.argmin(loss))] -= 1
    while f.sum() < table:
        gain = np.where(used & (f < most), hist * np.log2((f + 1) / np.maximum(f, 1)), -1.0)
        if gain.max() <= 0:
            break
        f[int(np.argmax(gain))] += 1
    return f


def cross_entropy(hist: np.ndarray, f: np.ndarray, table: int = TABLE) -> float:
    used = hist > 0
    return float((hist[used] * np.log2(table / f[used])).sum() / hist.sum())


def dtans_bits(hist: np.ndarray, bits: int, row: int) -> float:
    """dtANS-LLM's bits a code.  Codes of 4 bits go in pairs (taken as independent, which `context` checks)."""
    if bits == 4:
        pair = np.outer(hist, hist).reshape(-1) / hist.sum()
        coded = cross_entropy(pair, slots(pair, most=255)) / 2
    else:
        coded = cross_entropy(hist, slots(hist, most=255))
    return coded + 48 / row


# ---- a real coder, to check the estimates


def rans_encode(code: np.ndarray, f: np.ndarray, streams: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """64 interleaved rANS streams, 32-bit states, 16-bit words.  The words in the order the decoder reads them."""
    n = len(code) // streams * streams
    start = np.concatenate([[0], np.cumsum(f)[:-1]]).astype(np.uint64)
    freq = f.astype(np.uint64)
    x = np.full(streams, 1 << 16, np.uint64)
    words = []
    for s in code[:n].reshape(-1, streams)[::-1]:
        fs = freq[s]
        out = x >= (fs << np.uint64(20))          # 32 bits of state, 12 of table: renormalize above f * 2^(32 - 12)
        words.append((x[out] & np.uint64(0xFFFF)).astype(np.uint16)[::-1])
        x = np.where(out, x >> np.uint64(16), x)
        x = ((x // fs) << np.uint64(12)) + x % fs + start[s]
    return np.concatenate(words)[::-1], x


def rans_decode(words: np.ndarray, x: np.ndarray, f: np.ndarray, n: int) -> np.ndarray:
    streams = len(x)
    symbol = np.repeat(np.arange(len(f)), f)
    start = np.concatenate([[0], np.cumsum(f)[:-1]]).astype(np.uint64)
    freq, x, at = f.astype(np.uint64), x.copy(), 0
    out = np.empty((n // streams, streams), np.uint8)
    for i in range(len(out)):
        slot = x & np.uint64(TABLE - 1)
        s = symbol[slot.astype(np.int64)]
        out[i] = s
        x = freq[s] * (x >> np.uint64(12)) + slot - start[s]
        need = x < (1 << 16)
        k = int(np.count_nonzero(need))
        x[need] = (x[need] << np.uint64(16)) | words[at:at + k].astype(np.uint64)
        at += k
    return out.reshape(-1)


def rans_measured(code: np.ndarray, levels: int) -> float:
    """Bits a code of the real coder, after decoding what it wrote; raises when that is not what went in."""
    hist = np.bincount(code, minlength=levels)
    f = slots(hist)
    words, x = rans_encode(code, f)
    n = len(code) // 64 * 64
    if not np.array_equal(rans_decode(words, x, f, n), code[:n]):
        raise RuntimeError("the rANS check did not give the codes back")
    return (len(words) * 16 + len(x) * 32 + levels * 12) / n


# ---- one tensor


def scan(job: tuple[str, int, int, str, int, int, int, int]) -> dict:
    """The counts of some experts of one tensor, read with plain reads."""
    path, offset, expert_bytes, kind, row, first, last, checks = job
    levels = 1 << CODE_BITS[kind]
    per = np.zeros((last - first, levels), np.int64)
    side: dict[str, np.ndarray] = {}
    ctx = {k: np.zeros((256, levels), np.int64) for k in ("left", "above", "scale")}
    coder = []
    with open(path, "rb", buffering=0) as fh:
        for e in range(first, last):
            fh.seek(offset + e * expert_bytes)
            raw = np.frombuffer(fh.read(expert_bytes), np.uint8)
            if len(raw) != expert_bytes:
                raise OSError(f"{path} ends early")
            code, fields, scale = unpack(kind, raw)
            per[e - first] = np.bincount(code, minlength=levels)
            for k, v in fields.items():
                side[k] = side.get(k, 0) + np.bincount(v, minlength=65536 if v.dtype == np.uint16 else 256)
            if e % CONTEXT_EVERY == 0:
                wide = code.astype(np.int64)
                grid = wide.reshape(-1, row)
                pairs = [("left", grid[:, :-1], grid[:, 1:]), ("above", grid[:-1], grid[1:])]
                if scale is not None:
                    pairs.append(("scale", scale.astype(np.int64), wide))
                for name, given, value in pairs:
                    joint = np.bincount((given * levels + value).reshape(-1), minlength=256 * levels)
                    ctx[name] += joint.reshape(256, levels)
            if checks and e == 0:
                coder.append((rans_measured(code, levels), entropy(per[e - first])))
    return {"per": per, "side": side, "ctx": ctx, "coder": coder}


def scan_tensor(pool: cf.Executor, path: str, offset: int, info: dict, step: int, check: bool) -> list[cf.Future]:
    n, size = info["experts"], info["bytes"] // info["experts"]
    return [pool.submit(scan, (path, offset, size, info["type"], info["row"], i, min(n, i + step),
                               int(check and i == 0)))
            for i in range(0, n, step)]


def summarize(info: dict, parts: list[dict]) -> dict:
    kind, row = info["type"], info["row"]
    bits, levels = CODE_BITS[kind], 1 << CODE_BITS[kind]
    per = np.concatenate([p["per"] for p in parts])
    hist = per.sum(0)
    weights = int(hist.sum())
    size, width = BLOCK_GEOMETRY[kind]
    blocks = weights // size
    expert_weights = weights / len(per)
    side = {k: sum(p["side"][k] for p in parts) for k in parts[0]["side"]}
    side_raw = width * 8 / size - bits                                 # bits a weight that are not the code
    side_fields = {}
    side_coded = float(RAW_BITS.get(kind, 0))
    for k, h in side.items():
        field_bits = 16 if len(h) == 65536 else 8 if kind == "Q6_K" else 6
        # a table of FP16 values costs its own entries
        coded = min(field_bits, entropy(h) + (np.count_nonzero(h) * 28 / h.sum() if len(h) == 65536 else 0))
        side_fields[k] = [field_bits, round(coded, 3)]
        side_coded += coded * h.sum() / weights
    expert_h = float(sum(entropy(h) * h.sum() for h in per) / weights)
    schemes = {
        "entropy, a table a tensor": entropy(hist),
        "entropy, a table an expert": expert_h + levels * 12 / expert_weights,
        "bitmap": bitmap_bits(hist, bits)[0],
        "bitmap, two classes": two_class_bits(hist, bits)[0],
        "dtANS": dtans_bits(hist, bits, row),
    }
    ctx = {k: conditional_gain(sum(p["ctx"][k] for p in parts)) for k in parts[0]["ctx"]}
    schemes["bound with context"] = max(0.0, expert_h - max(ctx.values()))
    coder = [c for p in parts for c in p["coder"]]
    return {**info, "weights": weights, "blocks": blocks, "bits": bits, "side_raw": side_raw, "side_coded": side_coded,
            "side_fields": side_fields, "code_bits": schemes, "context_gain": ctx,
            "bitmap_k": bitmap_bits(hist, bits)[1], "top_share": float(hist.max() / weights), "coder": coder}


def total(rows: list[dict]) -> dict:
    """Several tensors of one format as one, by bytes."""
    original = sum(r["bytes"] for r in rows)
    out: dict = {"bytes": original, "tensors": len(rows), "ratio": {}, "code_bits": {}}
    weights = sum(r["weights"] for r in rows)

    def mean(get) -> float:
        return sum(get(r) * r["weights"] for r in rows) / weights

    for s in rows[0]["code_bits"]:
        # a tensor a scheme makes larger stays as it is
        coded = sum(min(r["bytes"], (r["code_bits"][s] + r["side_coded"]) * r["weights"] / 8) for r in rows)
        out["ratio"][s] = original / coded
        out["code_bits"][s] = mean(lambda r, s=s: r["code_bits"][s])
    ratios = [r["bytes"] * 8 / ((r["code_bits"]["entropy, a table an expert"] + r["side_coded"]) * r["weights"])
              for r in rows]
    out["tensor_range"] = [min(ratios), max(ratios)]
    out["context_gain"] = {k: mean(lambda r, k=k: r["context_gain"][k]) for k in rows[0]["context_gain"]}
    out["side_bits"] = [mean(lambda r: r["side_raw"]), mean(lambda r: r["side_coded"])]
    out["side_fields"] = {k: [v[0], round(mean(lambda r, k=k: r["side_fields"][k][1]), 3)]
                          for k, v in rows[0]["side_fields"].items()}
    out["top_share"] = mean(lambda r: r["top_share"])
    coder = [c for r in rows for c in r["coder"]]
    if coder:
        out["coder"] = [float(np.mean([c[0] for c in coder])), float(np.mean([c[1] for c in coder])), len(coder)]
    return out


# ---- this machine's speeds


def _threads(n: int, work) -> float:
    """Bytes a second of `work(i)` (returns its bytes) on n threads together."""
    with cf.ThreadPoolExecutor(n) as pool:
        t = time.perf_counter()
        done = sum(pool.map(work, range(n)))
        return done / (time.perf_counter() - t)


def ram_speed(threads: int) -> float:
    """Reading: a sum over 256 MiB a thread, past every cache; the best of five."""
    a = np.ones((threads, (256 << 20) // 8), np.int64)
    return max(_threads(threads, lambda i: (a[i].sum(), a[i].nbytes)[1]) for _ in range(5))


def drive_speed(path: str, spans: list[tuple[int, int]], threads: int, how: str) -> float:
    """Reading experts in a mixed order, their pages dropped first.

    `direct` is O_DIRECT, `pread` goes through the page cache, `mmap` faults a page at a time."""
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if how == "direct" else 0))
    try:
        size = os.fstat(fd).st_size
        if how != "direct":
            for at, n in spans:
                os.posix_fadvise(fd, at & ~4095, n + 8192, os.POSIX_FADV_DONTNEED)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        view = mmap.mmap(fd, size, prot=mmap.PROT_READ) if how == "mmap" else None
        if view is not None:
            view.madvise(mmap.MADV_RANDOM)
        pages = np.frombuffer(view, np.uint8) if view is not None else None

        def work(i: int) -> int:
            done = 0
            buf = mmap.mmap(-1, max(n for _, n in spans) + 8192)
            for at, n in spans[i::threads]:
                if pages is not None:
                    int(pages[at:at + n:4096].sum())
                else:
                    lo = at & ~4095
                    os.preadv(fd, [memoryview(buf)[:(at + n - lo + 4095) & ~4095]], lo)
                done += n
            return done

        rate = _threads(threads, work)
        pages = None                           # the view cannot close while an array looks into it
        if view is not None:
            view.close()
        return rate
    finally:
        os.close(fd)


def break_even(gbps: float, ratio: float) -> tuple[float, float]:
    """The decoder's output (GB/s) from which packed reads win: while it reads, and after it has read."""
    return gbps, gbps / (1 - 1 / ratio) if ratio > 1 else float("inf")


# ---- the program


def main() -> int:
    ap = argparse.ArgumentParser(description="How far a GGUF's expert weights could be packed without loss.")
    ap.add_argument("model", nargs="+", type=Path)
    ap.add_argument("--types", default="IQ4_XS,Q4_K,Q5_K,Q6_K,Q8_0,BF16")
    ap.add_argument("--match", default="_exps.", help="the tensors whose name has this in it")
    ap.add_argument("--every", type=int, default=1, help="only every Nth tensor of them")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--speeds", action="store_true",
                    help="measure RAM and the model's drive, print the break-even rates")
    ap.add_argument("--link", action="append", default=[], metavar="NAME=GBPS",
                    help="another path to price (PCIe=46.2)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    kinds = a.types.split(",")
    if bad := [k for k in kinds if k not in CODE_BITS]:
        ap.error(f"no field layout for {', '.join(bad)} (there is one for {', '.join(CODE_BITS)})")
    out: dict = {"models": {}}
    speeds_from: tuple[str, list[tuple[int, int]]] | None = None
    best = 1.0
    for path in a.model:
        gguf = GGUFFile(path)
        everything = [t for t in gguf.tensors if a.match in t.name]
        picked = [t for t in everything if t.type_name in kinds and len(t.shape) == 3][::a.every]
        all_bytes = sum(t.expected_bytes() or 0 for t in everything)
        if not picked:
            print(f"{path.name}: no expert tensors of {a.types}")
            continue
        infos: list[dict] = [{"name": t.name, "type": t.type_name, "row": t.shape[0], "experts": t.shape[2],
                              "bytes": t.expected_bytes()} for t in picked]
        seen: set[str] = set()
        with cf.ProcessPoolExecutor(a.jobs) as pool:
            futures: list[list[cf.Future]] = []
            for t, info in zip(picked, infos):
                # the coder is checked on the first expert of the first, and then of every tenth, tensor
                check = info["type"] not in seen or len(futures) % 10 == 0
                seen.add(info["type"])
                futures.append(scan_tensor(pool, str(path), gguf.data_start + t.offset, info, 32, check))
            rows = [summarize(info, [f.result() for f in fs]) for info, fs in zip(infos, futures)]
        groups = {k: total([r for r in rows if r["type"] == k]) for k in kinds if any(r["type"] == k for r in rows)}
        out["models"][path.name] = {"experts_bytes": all_bytes, "types": groups, "tensors": rows}
        print(f"\n{path.name}: {all_bytes / 1e9:.1f} GB of experts, "
              f"{sum(r['bytes'] for r in rows) / 1e9:.1f} GB read here")
        for k, g in groups.items():
            print(f"\n  {k}: {g['bytes'] / 1e9:.2f} GB in {g['tensors']} tensors; the codes are "
                  f"{CODE_BITS[k]} of {BLOCK_GEOMETRY[k][1] * 8 / BLOCK_GEOMETRY[k][0]:.3f} bits a weight; "
                  f"the most frequent code "
                  f"has {100 * g['top_share']:.1f}%")
            for s, r in g["ratio"].items():
                print(f"    {s:28s} {g['code_bits'][s]:6.3f} bits a code   ratio {r:.3f}")
            if "coder" in g:
                print(f"    real rANS, decoded again: {g['coder'][0]:.3f} bits "
                      f"against an entropy of {g['coder'][1]:.3f} "
                      f"({g['coder'][2]} experts)")
            print(f"    tensors from {g['tensor_range'][0]:.3f} to {g['tensor_range'][1]:.3f}; known before: "
                  + ", ".join(f"{c} {v:.4f}" for c, v in g["context_gain"].items()) + " bits")
            if g["side_fields"]:
                print("    side fields, bits raw -> coded: "
                      + ", ".join(f"{f} {v[0]} -> {v[1]:.2f}" for f, v in g["side_fields"].items()))
            best = max(best, g["ratio"]["entropy, a table an expert"])
        if speeds_from is None:
            spans = []
            for t in picked:
                size = (t.expected_bytes() or 0) // t.shape[2]
                spans += [(gguf.data_start + t.offset + e * size, size) for e in range(t.shape[2])]
            rng = np.random.default_rng(5)
            speeds_from = (str(path), [spans[i] for i in rng.permutation(len(spans))[:2048]])
    paths: list[tuple[str, float]] = []
    if a.speeds and speeds_from is not None:
        name, spans = speeds_from
        paths.append(("RAM", max(ram_speed(n) for n in (2, 4, 8)) / 1e9))
        if sys.platform == "linux":
            third = len(spans) // 3
            for i, how in enumerate(("direct", "pread", "mmap")):
                paths.append((f"drive, {how}", drive_speed(name, spans[i * third:(i + 1) * third], 8, how) / 1e9))
    for link in a.link:
        name, _, rate = link.partition("=")
        paths.append((name, float(rate)))
    if paths:
        print(f"\nThe decoder's output from which packed reads win, at the best ratio found ({best:.3f}):")
        print(f"  {'path':14s} {'reads raw':>10s}  {'beside the read':>16s}  {'after the read':>15s}  {'at most':>8s}")
        out["speeds"] = {}
        for name, rate in paths:
            beside, after = break_even(rate, best)
            out["speeds"][name] = {"gbps": rate, "beside": beside, "after": after}
            print(f"  {name:14s} {rate:8.2f} GB/s {beside:12.2f} GB/s {after:11.1f} GB/s  {best:7.3f}x")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
