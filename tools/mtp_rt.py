# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <Strata>/mtp-bf16/mtp-q2_0.gguf --out <Strata>/mtp-bf16/rt

Writes
  experts.bin   512 routed experts in the engine's blob layout (`include/strata/kernels/cpu/expert.hpp`): gate/up
                rows interleaved (2r = gate r, 2r+1 = up r), then down rows; the Q2_0 codes in one plane and the fp16
                scales in another.  A lossless relayout of the GGUF's Q2_0 blocks (same bytes, `cpu_expert_fixture.py`).
  dense.bin     every other tensor: the large projections quantized to Q8_0 (ggml's reference rounding) so the
                engine's multi-column MMVQ can run them; the hyper-connection and router weights kept BF16; the
                RMSNorm weights as F32 with the Gemma "+1" applied (vLLM GemmaRMSNorm scales by 1 + w).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)

From a model GGUF whose file carries the draft layer (llama.cpp's qwen4exp converter writes it as the last block,
`blk.<n_layer>.`, nextn_predict_layers = 1: Qwen4-35B-A3B's files), the same files straight from that block:

    python tools/mtp_rt.py --nextn <model>/<first shard>.gguf --out <model>/mtp-rt

The converter's changes are undone: eh_proj is fc_embedding | fc_hidden side by side (its input columns),
hc_*_down_inject the down rows then the inject rows, the indexer's q and k projections one matrix again.  Its norms
already carry the "+1" (every `*norm.weight`, and the indexer's), so they are written as they are.  Any tensor type
gguf-py dequantizes is read; the routed experts are quantized to Q2_0 (tools/mtp_pack.py's per-block scale search),
the rest as above.  The shape comes from the file, so the engine built for its geometry reads it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray, h: int = H, ff: int = FF) -> bytes:
    """gu: (2 ff, h / 64 * 18) Q2_0 rows (gate rows 0..ff-1, up rows ff..2 ff-1); dn: (h, ff / 64 * 18).
    Flash-Next: (1280, 720) and (2560, 180)."""
    gub = gu.reshape(2 * ff, h // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(h, ff // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == 3 * (h * ff * 18 // 64), len(out)
    return out


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, rounded to nearest even (exact for values that came from BF16)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_nextn(first_shard: Path, out: Path) -> int:
    """The runtime files from the draft layer a model GGUF carries (the module docstring)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mtp_pack import q2_0  # noqa: E402
    from gguf import quants  # noqa: E402

    # the shards beside the first (<name>-00001-of-0000N.gguf), the metadata from the first
    stem = first_shard.name
    shards = [first_shard]
    if "-00001-of-" in stem:
        n = int(stem.split("-00001-of-")[1].split(".")[0])
        shards = [first_shard.with_name(stem.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(1, n + 1)]
    readers = [gguf.GGUFReader(str(p)) for p in shards]

    def field(name: str):
        f = readers[0].fields.get(name)
        return None if f is None else f.contents()

    arch = field("general.architecture")
    n_layer, n_next = int(field(f"{arch}.block_count")), int(field(f"{arch}.nextn_predict_layers") or 0)
    if n_next != 1:
        raise SystemExit(f"{first_shard}: nextn_predict_layers is {n_next}, not one draft layer")
    blk = f"blk.{n_layer - 1}."
    raw = {t.name[len(blk):]: t for r in readers for t in r.tensors if t.name.startswith(blk)}
    if "nextn.eh_proj.weight" not in raw:
        raise SystemExit(f"{first_shard}: no {blk}nextn.eh_proj.weight: the file carries no draft layer")

    def f32(name: str) -> np.ndarray:
        t = raw[name]
        return np.asarray(quants.dequantize(np.asarray(t.data), t.tensor_type), dtype=np.float32)

    eh = f32("nextn.eh_proj.weight")                       # (n_embd, 2 n_embd): [e ; h] columns
    h = eh.shape[0]
    hc_lr = raw["hc_attn_up.weight"].shape[0]
    iq = f32("indexer.q_proj.weight")
    ik = f32("indexer.k_proj.weight")
    dense: list[tuple[str, np.ndarray, str]] = [       # (name, float32 value, kind)
        ("fc_embedding.weight", eh[:, :h], "q8_0"), ("fc_hidden.weight", eh[:, h:], "q8_0"),
        ("pre_fc_norm_embedding.weight", f32("nextn.enorm.weight"), "f32"),
        ("pre_fc_norm_hidden.weight", f32("nextn.hnorm.weight"), "f32"),
        ("hyper_connection_mixer.hc_norm.weight", f32("nextn.hc_head_norm.weight"), "f32"),
        ("hyper_connection_mixer.input_mix_weight_down.weight", f32("nextn.hc_head_down.weight"), "bf16"),
        ("hyper_connection_mixer.input_mix_weight_up.weight", f32("nextn.hc_head_up.weight"), "bf16"),
    ]
    for gg, hf in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        di = f32(f"hc_{gg}_down_inject.weight")              # (hc_lr + hc, hc n_embd)
        dense += [(f"{hf}.hc_norm.weight", f32(f"hc_{gg}_norm.weight"), "f32"),
                  (f"{hf}.input_mix_weight_down.weight", di[:hc_lr], "bf16"),
                  (f"{hf}.block_inject_weight.weight", di[hc_lr:], "bf16"),
                  (f"{hf}.input_mix_weight_up.weight", f32(f"hc_{gg}_up.weight"), "bf16")]
    dense += [("mlp.gate.weight", f32("ffn_gate_inp.weight"), "bf16"),
              ("mlp.shared_expert_gate.weight", f32("ffn_gate_inp_shexp.weight").reshape(1, -1), "bf16"),
              ("mlp.shared_expert.gate_proj.weight", f32("ffn_gate_shexp.weight"), "q8_0"),
              ("mlp.shared_expert.up_proj.weight", f32("ffn_up_shexp.weight"), "q8_0"),
              ("mlp.shared_expert.down_proj.weight", f32("ffn_down_shexp.weight"), "q8_0"),
              ("self_attn.indexer.index_qk_proj.weight", np.concatenate([iq, ik], axis=0), "q8_0"),
              ("self_attn.indexer.q_layernorm.weight", f32("indexer.q_norm.weight"), "f32"),
              ("self_attn.indexer.k_layernorm.weight", f32("indexer.k_norm.weight"), "f32"),
              ("self_attn.q_proj.weight", f32("attn_q.weight"), "q8_0"),
              ("self_attn.k_proj.weight", f32("attn_k.weight"), "q8_0"),
              ("self_attn.v_proj.weight", f32("attn_v.weight"), "q8_0"),
              ("self_attn.o_proj.weight", f32("attn_output.weight"), "q8_0"),
              ("self_attn.q_norm.weight", f32("attn_q_norm.weight"), "f32"),
              ("self_attn.k_norm.weight", f32("attn_k_norm.weight"), "f32")]

    out.mkdir(parents=True, exist_ok=True)
    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, x, kind in dense:
            if kind == "f32":
                x = x.reshape(-1)
                data, rows, cols = x.astype(np.float32).tobytes(), 1, x.size
            else:
                x = x.reshape(x.shape[0], -1)
                rows, cols = x.shape
                data = q8_0(x) if kind == "q8_0" else bf16_bits(x).tobytes()
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(data)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(data)}")
            off += len(data)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    gate, up, down = raw["ffn_gate_exps.weight"], raw["ffn_up_exps.weight"], raw["ffn_down_exps.weight"]
    n_expert, ff = int(gate.shape[2]), int(gate.shape[1])   # ggml order: (h, ff, n_expert)
    with open(out / "experts.bin", "wb") as f:
        for e in range(n_expert):
            def one(t):
                return np.asarray(quants.dequantize(np.asarray(t.data[e]), t.tensor_type), dtype=np.float32)
            g_, u_, d_ = one(gate), one(up), one(down)        # (ff, h), (ff, h), (h, ff)
            gu = np.concatenate([q2_0(g_).reshape(ff, -1), q2_0(u_).reshape(ff, -1)], axis=0)
            f.write(blob_of(gu, q2_0(d_).reshape(h, -1), h, ff))
    blob = 3 * (h * ff * 18 // 64)
    print(f"{blk}: experts.bin {n_expert} x {blob} B (Q2_0), dense.bin {off} B, {len(lines)} tensors -> {out}")
    for line in lines:
        print("  " + line)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", help="the MTP GGUF tools/mtp_pack.py wrote (Qwen3.8-Flash-Next)")
    src.add_argument("--nextn", help="a model GGUF (its first shard) whose last block is the draft layer")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.nextn:
        return from_nextn(Path(a.nextn), Path(a.out))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    gu = np.asarray(tens["mtp.layers.0.mlp.experts.gate_up_proj"].data)
    dn = np.asarray(tens["mtp.layers.0.mlp.experts.down_proj"].data)
    assert gu.shape == (NE, 2 * FF, 720) and dn.shape == (NE, H, 180), (gu.shape, dn.shape)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(blob_of(gu[e], dn[e]))
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in tens.items():
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            if int(t.tensor_type) == 0:        # F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                arr = (data.astype(np.float32) + 1.0)
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:                              # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {NE * BLOB} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for line in lines:
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
