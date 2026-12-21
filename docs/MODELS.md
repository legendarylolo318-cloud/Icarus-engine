<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Choosing a Model

Not sure which model to pick? Run `icarus --setup` and **press Enter** — Icarus inspects your RAM, VRAM, and helper PC and picks the best fit automatically.

> **Jump to:** [Quick Pick](#a-quick-pick) · [Installing &amp; Loading](#installing-and-loading-models) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Ornith-1.5](#ornith-15) · [Qwen3.8-Flash-Next](#qwen38-flash-nexts-versions-and-sizes)

---

## A quick pick

| Your hardware | Recommended starting point |
| --- | --- |
| **24–45 GB RAM + VRAM combined** | **Qwen4-35B-A3B** (`UD-Q3_K_XL` to `UD-Q8_K_XL`) |
| **21–46 GB RAM** | **Ornith-1.5-35B-A3B** |
| **32 GB+ RAM** | **Qwen3.8-Flash-Next** (let setup pick the size) |
| **Two PCs with a helper** | **Qwen3.8-Flash-Next `UD-IQ4_XS`** or **Ornith-1.5-122B** |

Setup asks four things in order: **model → version → quantization author → size**. Extras (images, translation, web search) keep sensible defaults on first install and can be changed anytime with `icarus change`.

---

## Installing and loading models

- **In the browser (`Models` tab):** Lists every installed model, whether it fits your PC, and buttons to **Load**, **Switch**, **Unload**, edit **Flags**, or **Set up** new models (from local GGUF files or Hugging Face). In-progress downloads and builds can be **Cancelled** anytime.
- **In the terminal:**
  - `icarus` starts in router mode (no model loaded until you pick one or send a request).
  - `icarus add /path/to/model` installs local GGUF files you already downloaded.
  - `icarus change` changes settings or adds another model.
  - `run-<model>.sh` launches a specific model directly.

---

## Qwen4-35B-A3B

Qwen's 35B MoE model (3B active per token). Runs on the Qwen3.8 engine compiled for its shape (setup builds it automatically once) and supports image reading via `mmproj` (auto-downloaded if missing, including for fine-tunes like `Qwen4-35B-A3B-OBLITERATED`).

Install Unsloth's GGUF ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) with `icarus add <folder with both shards>`. Each size ships as **two shards**: the model shard and an n-gram ("engram") table shard (read on demand, never stored in VRAM).

| Size | Model shard | Table shard | RAM + VRAM needed | Speed (with MTP) |
| --- | ---: | ---: | ---: | ---: |
| **UD-Q3_K_XL** | 19.4 GB | 11.5 GB | ~24 GB | 104 tok/s |
| **UD-Q4_K_XL** | 24.7 GB | 11.5 GB | ~29 GB | 95 tok/s |
| **UD-Q5_K_S** | 25.9 GB | 15.4 GB | ~30 GB | 91 tok/s |
| **UD-Q6_K_XL** | 30.5 GB | 21.8 GB | ~35 GB | 83 tok/s |
| **UD-Q8_K_XL** | 40.5 GB | 21.8 GB | ~45 GB | 74 tok/s |
| **BF16** | 71.8 GB | 41.0 GB | ~76 GB | 3–4 tok/s *(spills to SSD)* |

- **Test setup:** RX 9070 XT (16 GB) + 31 GB RAM + helper laptop (RTX 4060 8 GB) over 1 GbE, warm, MTP on. *(Without MTP: Q6 ~61 tok/s, Q8 ~55–64 tok/s.)*
- **Custom engram table:** Pass `--ple-table <file>` to use one of Unsloth's standalone `engram/` tables (IQ4_NL 12 GB up to BF16 41 GB).

---

## Ornith-1.5

Ornith AI's Qwen3.5-family MoE (MIT license) with text + vision, 262K context, and MTP drafting.

### Ornith-1.5-35B-A3B (`--family ornith`)
From [ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) (35B total, 3B active):

| Size | Download | RAM needed | VRAM |
| --- | ---: | ---: | ---: |
| **GSQ-RCO-3BIT** | 13.0 GB | ~21 GB | 4 GB+ |
| GSQ-RCO-3.5BIT | 15.2 GB | ~24 GB | 6 GB+ |
| **Q4_K_M** | 21.7 GB | ~30 GB | 4 GB+ |
| Q5_K_M | 25.3 GB | ~34 GB | 6 GB+ |
| **Q6_K** | 29.2 GB | ~38 GB | 6 GB+ |
| Q8_0 | 37.8 GB | ~46 GB | 6 GB+ |
| **BF16** | 71.1 GB | ~80 GB | 8 GB+ |

- `GSQ-RCO` sizes are a [community reproduction](https://huggingface.co/pfeifferj/Ornith-1.5-35B-A3B-GSQ-RCO-GGUF) (no MTP layer; uses Ornith's vision reader).
- An uncensored variant ([dealignai/Ornith-1.5-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Ornith-1.5-35B-A3B-UNCENSORED-GGUF)) is available via `--family ornith-uncensored` (`Q4_K_M`–`Q8_0`).

### Ornith-1.5-122B
Install from local GGUF files via `icarus add <file>`. Unsloth's `UD-IQ3_XXS` (50 GB, with MTP) ran at **36 tok/s** on two PCs with a helper ([NET_EXPERTS.md](NET_EXPERTS.md)).

---

## Qwen3.8-Flash-Next's versions and sizes

Smaller quantizations use less RAM and run faster; larger ones give better quality. Setup automatically picks the highest quality that fits (**IQ3_S**, then **IQ3_XXS**, or **UD-IQ4_XS** on 80 GB+ Ryzen AI Max).

| Version | Size | Download | RAM needed | Speed &amp; quality |
| --- | --- | ---: | ---: | --- |
| Original / Swift 1.5 | **Q2_0** | 66 GB | ~48 GB | Fastest; good |
| Original / Swift 1.5 | **IQ2_XS** | 68 GB | ~48 GB | Near Q2_0 speed; slightly better |
| Original / Swift 1.5 | **IQ3_XXS** | 76 GB | ~60 GB | Slower; very good |
| Original / Swift 1.5 | **IQ3_S** | 84 GB | ~62 GB | Slow; matches original quality |
| Coder | **IQ1_M** | 58 GB | ~32 GB | Fast; strong at code, weaker elsewhere |
| Sync | **Sync-XS / S / M** | 58–68 GB | 24 / 32 / 48 GiB | Mixed-bit `bih3` packs (`Sync-S` needs ≥12 GiB VRAM) |
| Signal-2 (Gyro) | **S** | 59.5 GB | ~36 GB | Fine-tune, TQK6/TQK7 (needs ~74 GiB peak RAM to load) |
| Gyro | **Gyro-S / M / L** | 58 / 92 / 108 GB | 36 / 43 / 59 GB | Slower; Gyro-M ≈ IQ3_XXS, Gyro-L best of Gyro |
| Gyro-Coder | **Gyro-Coder / L** | 76 / 84 GB | 26 / 35 GB | Code-focused Gyro quants |
| Unsloth | **UD-Q2_0 – UD-Q3_K_XL** | 71–90 GB | 48 GB+ | Unsloth Dynamic v3.1 (slow under 61–80 GB RAM) |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB+ | Better than IQ3_S (slow under ~84 GB RAM) |
| Unsloth *(exp.)* | **UD-Q4_K_XL – Q8_0** | 111–188 GB | 48–136 GB | High-RAM systems; >UD-Q4_K_XL untested in Icarus |
| AtomicChat | **AD-4.27 / 5.00bpw** | 94 / 110 GB | ~61 GB | Similar to IQ3_S (`AD-3.84bpw` MXFP4 unsupported) |

<details>
<summary>Model sources &amp; variant notes</summary>

- **Original:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) quantized by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).
- **Swift 1.5:** [ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) — shorter thinking at similar quality.
- **Coder:** [ISTA-DASLab Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) — half the experts, optimized for English code.
- **Signal-2:** [agentionai/Signal-2-Flash-Next-Gyro-GGUF](https://huggingface.co/agentionai/Signal-2-Flash-Next-Gyro-GGUF) — Gyro fine-tune with vision.
- **Sync:** [Sync-XS](https://huggingface.co/hiru2005/Sync-XS), [Sync-S](https://huggingface.co/hiru2005/Sync-S), [Sync-M](https://huggingface.co/sync-strata/Sync-M) + [shared files](https://huggingface.co/hiru2005/Sync-shared).
- **Gyro / Gyro-Coder:** [Gyro](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) and [Gyro-Coder](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF).
- **Unsloth:** [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF).
- **Abliterated:** [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF), [SC117](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF), and [SC117 Swift 1.5](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF).
- **AtomicChat:** [AtomicChat/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF).

</details>

More technical details are in [DETAILS.md](DETAILS.md#which-model). Each model carries its own license (see [DETAILS.md](DETAILS.md#credits-and-licenses) and [NOTICE](../NOTICE)).
