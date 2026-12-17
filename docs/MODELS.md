<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# The models in full

This page covers Qwen4-35B-A3B, Ornith-1.5 and Qwen3.8-Flash-Next. `icarus --setup` asks which one you want and
recommends a size that fits your PC. **Not sure? Press Enter.**

## A quick pick

| Your PC | A good start |
| --- | --- |
| 24 to 45 GB of RAM and VRAM together | Qwen4-35B-A3B, UD-Q3_K_XL to UD-Q8_K_XL |
| 21 to 46 GB of RAM | Ornith-1.5-35B-A3B |
| 32 GB of RAM or more | Qwen3.8-Flash-Next, the size setup recommends |
| Two PCs with a helper | Qwen3.8-Flash-Next UD-IQ4_XS (setup counts both PCs' memory), or Ornith-1.5-122B |

Setup asks four things, in this order: the model, its version, whose quantization (who made the files), and the size.
The rest (image generation, translation, web search, and the like) keeps its defaults on a first install; run
`icarus change` to choose them. See [how setup asks and recommends](DETAILS.md#how-setup-asks-and-recommends)
and [the low-RAM mode](DETAILS.md#less-ram-than-the-model-the-low-ram-mode). GGUF files you already have are installed
with `icarus add <file>` ([DETAILS](DETAILS.md#installing-from-your-own-gguf-files---gguf)).

## Installing and loading models

The page's **Models** tab lists every model the server knows - its name, quantization, context, whether it fits this
PC and why, and a status square - with **Load**, **Switch**, **Unload** and **Flags** per model, and **Set up** for
one without a run config yet.

Installing runs as a job with progress, from GGUF files you have or from a Hugging Face repository. **Set up** shows
the exact command the server will run (`python3 setup.py --setup --gguf <the model's files> --yes --no-start --json`)
and runs it once you confirm; nothing is loaded or stopped, so load the model from the table afterwards.
A job that has not finished yet has a **Cancel** button: it stops the job - a setup's `setup.py` process is killed
and a download stops at its next check - and the card then reads Cancelled.

After the first setup, `icarus` and `./setup.sh` start Icarus with no model loaded (router mode): **Load** swaps the
server into that model - it finishes the requests in flight, then restarts into the model's config - and the page
shows a banner while it comes back. A request for a model with a config starts its load and is answered with 503
until it is ready. In a terminal, `icarus add <file>` installs GGUF files you have, `icarus change` changes a model's
settings, and `run-<model>.sh` starts one model directly.

## Qwen4-35B-A3B

Qwen's 35B model with 3B active a token, the same layer design as Qwen3.8-Flash-Next at a smaller width. It runs on
the Qwen3.8 engine built for its shape (setup builds it once). Install Unsloth's GGUF files
([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) with
`icarus add <folder with both shards>`. It reads pictures too: setup uses an `mmproj*.gguf` beside the model files
when its width is the model's (2048), else downloads llama.cpp's Qwen4-35B-A3B reader (0.6 GB). Fine-tunes that keep
the vision tower, such as OBLITERATUS's Qwen4-35B-A3B-OBLITERATED, read pictures with the same file.

Every file comes as two shards. The first holds the model. The second holds its n-gram ("engram") table, which is read
from the file a few rows a token and never put on the GPU.

| Size | Model shard | Table shard | RAM + VRAM (about) | Answering speed |
| --- | ---: | ---: | ---: | ---: |
| **UD-Q3_K_XL** | 19.4 GB | 11.5 GB | 24 GB | 104 tokens/s |
| **UD-Q4_K_XL** | 24.7 GB | 11.5 GB | 29 GB | 95 tokens/s |
| **UD-Q5_K_S** | 25.9 GB | 15.4 GB | 30 GB | 91 tokens/s |
| **UD-Q6_K_XL** | 30.5 GB | 21.8 GB | 35 GB | 83 tokens/s |
| **UD-Q8_K_XL** | 40.5 GB | 21.8 GB | 45 GB | 74 tokens/s |
| **BF16** | 71.8 GB | 41.0 GB | 76 GB | 3-4 tokens/s on the PC below |

- **RAM + VRAM** is the model shard plus about 4 GB, held by the RAM and the GPU together (the helper PC's memory
  counts too). The table shard is extra: in spare RAM it is read from memory, otherwise from the disk, which is slower.
- **Speeds** are while answering, warm, with MTP drafting (setup turns it on), on a Radeon RX 9070 XT 16 GB with
  31 GB of RAM and a helper laptop (GeForce RTX 4060 8 GB) over a gigabit cable. Without drafting, Q6 gave 61 and
  Q8 55-64 tokens/s.
- **BF16** does not fit that PC and reads much of itself from the disk; a helper PC does not take its experts.
- **Another table:** Unsloth also publishes the table alone at four precisions (`engram/`: BF16 41 GB, Q8_0 22 GB,
  Q5_1 15 GB, IQ4_NL 12 GB). `--ple-table <file>` (in the window: under Advanced) uses one of them instead of the
  file's own. Without it the file's own table is used.

## Ornith-1.5

Ornith AI's Qwen3.5-family MoE (MIT). It reads text and images, takes up to a 262K context and drafts with its MTP
layer. It runs on the plain engine.

**[Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF)** (35B, 3B a token) is in setup
(`--family ornith`):

| Size | Download | RAM (about) | VRAM |
| --- | ---: | ---: | ---: |
| **GSQ-RCO-3BIT** | 13.0 GB | 21 GB | 4 GB and up |
| GSQ-RCO-3.5BIT | 15.2 GB | 24 GB | 6 GB and up |
| **Q4_K_M** | 21.7 GB | 30 GB | 4 GB and up |
| Q5_K_M | 25.3 GB | 34 GB | 6 GB and up |
| **Q6_K** | 29.2 GB | 38 GB | 6 GB and up |
| Q8_0 | 37.8 GB | 46 GB | 6 GB and up |
| **BF16** | 71.1 GB | 80 GB | 8 GB and up |

- The GSQ-RCO sizes are a [community reproduction](https://huggingface.co/pfeifferj/Ornith-1.5-35B-A3B-GSQ-RCO-GGUF)
  of the method, without the MTP layer; they read pictures with Ornith AI's picture reader.
- [Ornith-1.5-35B-A3B-UNCENSORED](https://huggingface.co/dealignai/Ornith-1.5-35B-A3B-UNCENSORED-GGUF)
  (`--family ornith-uncensored`, Q4_K_M to Q8_0) removes the refusals; its safety filtering is reduced too, so check
  what it writes.

**Ornith-1.5-122B** is installed from its GGUF files with `icarus add <file>`. Unsloth's UD-IQ3_XXS (50 GB, with its MTP layer)
answered at 36 tokens/s on two PCs with a helper ([the README's numbers](../README.md#how-fast-is-it)); a helper PC
takes the experts the main PC does not hold ([NET_EXPERTS](NET_EXPERTS.md)).

More on each version is in [DETAILS](DETAILS.md#or-models-other-than-qwen38-flash-next-ornith-15-llm-jp-41-qwen36-35b-a3b-qwen35-9b-glm-53-flash).

## Qwen3.8-Flash-Next's versions and sizes

The same model, compressed by different amounts. Smaller sizes need less RAM and run faster, larger ones answer better.
Sizes and RAM are in GB (Sync's in GiB). setup recommends the best quality that fits: **IQ3_S** where it fits,
else **IQ3_XXS**, else the next that fits (UD-IQ4_XS on a Ryzen AI Max with 80 GB or more).

| Version | Size | Download | RAM (about) | Speed and quality |
| --- | --- | ---: | ---: | --- |
| the original, Swift 1.5 | **Q2_0** | 66 GB | 48 GB | fastest; good |
| the original, Swift 1.5 | **IQ2_XS** | 68 GB | 48 GB | close to Q2_0's speed, a bit better |
| the original, Swift 1.5 | **IQ3_XXS** | 76 GB | 60 GB | slower; very good |
| the original, Swift 1.5 | **IQ3_S** | 84 GB | 62 GB | slow; as the original model |
| Coder | **IQ1_M** | 58 GB | 32 GB | fast; good at code, weaker elsewhere |
| Signal-2 (Gyro) | **S** | 59.5 GB | 36 GB (38 GB of RAM and VRAM) | a fine-tune, 48 layers x 512 experts, TQK6 / TQK7 |
| Sync | **Sync-XS** | 58 GB | 24 GiB | mixed-bit bih3 pack |
| Sync | **Sync-S** | 62 GB | 32 GiB, at least 12 GiB VRAM | mixed-bit bih3 pack |
| Sync | **Sync-M** | 68 GB | 48 GiB | mixed-bit bih3 pack |
| Gyro | **Gyro-S** | 58 GB | 36 GB (38 GB of RAM and VRAM) | slow; below the 2-3-bit sizes |
| Gyro | **Gyro-M** | 92 GB | 43 GB (45 GB of RAM and VRAM) | slow; about IQ3_XXS |
| Gyro | **Gyro-L** | 108 GB | 59 GB (61 GB of RAM and VRAM) | slower than Gyro-M; the best of the Gyro sizes |
| Gyro-Coder | **Gyro-Coder-L** | 84 GB | 35 GB (37 GB of RAM and VRAM) | slower than Gyro-M; good at code, weaker elsewhere |
| Gyro-Coder | **Gyro-Coder** | 76 GB | 26 GB (28 GB of RAM and VRAM) | about Gyro-M's speed; below Gyro-Coder-L |
| Unsloth | **UD-Q2_0**, **UD-IQ2_XS**, **UD-Q2_K_XL**, **UD-IQ3_XXS**, **UD-Q3_K_XL** | 71-90 GB | 48 GB | Unsloth Dynamic v3.1's 2 to 3 bits; slow with less than about 61-80 GB of RAM |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB | slow with less than about 84 GB of RAM; better than IQ3_S |
| Unsloth (experimental) | **UD-Q4_K_XL** | 111 GB | 48 GB | slow on a 64 GB PC; better still |
| Unsloth (experimental) | **UD-Q5_K_XL**, **UD-Q6_K_XL**, **Q8_0** | 158-188 GB | 108-136 GB | for PCs with a lot of RAM; Q8_0 the closest to the original |
| AtomicChat | **AD-4.27bpw**, **AD-5.00bpw** | 94, 110 GB | 61 GB | about IQ3_S's speed and quality |

- **The original:** Qwen's [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
  [compressed](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) by ISTA-DASLab.
- **[Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF):** UkisAI's fine-tune.
  It thinks shorter before it answers, at much the same quality.
- **[Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF):** ISTA-DASLab's version for
  code, with half the experts; weaker outside code and in languages other than English.
- **[Signal-2](https://huggingface.co/agentionai/Signal-2-Flash-Next-Gyro-GGUF):** agentionai's fine-tune,
  quantized in Gyro's formats. It reads images. It uses 36 GB of RAM (38 GB of RAM and VRAM) at run time, but
  the first install offers it only on a PC with about 74 GiB of peak RAM for loading.
- **Sync:** hiruhiru2005's [Sync-XS](https://huggingface.co/hiru2005/Sync-XS),
  [Sync-S](https://huggingface.co/hiru2005/Sync-S) and [Sync-M](https://huggingface.co/sync-strata/Sync-M) packs.
  The [shared files](https://huggingface.co/hiru2005/Sync-shared) are downloaded once; the original model's picture
  reader is needed for images. None are bundled.
- **[Gyro](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)** and
  **[Gyro-Coder](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF):** agentionai's quantizations.
  Where the RAM is short, the VRAM makes up for it (RAM and VRAM together, in brackets).
- **[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF):** 2- to 8-bit versions of the original.
  Experts that do not fit the RAM are read from the SSD while it answers. Those larger than UD-Q4_K_XL are
  experimental and have not been run in Icarus.
- **[huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)**,
  **[SC117](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)** and
  [SC117's Swift 1.5](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) remove
  the refusal direction; their safety filtering is weaker too.
- **[AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF):** an n-gram table at 5 bits
  (AD-4.27bpw) or 8 bits (AD-5.00bpw). AD-3.84bpw uses a format Icarus's kernels do not read (MXFP4).

All of the model's experts ([how it works](../README.md#how-it-works)) are kept in RAM.
More detail on each version is in [DETAILS](DETAILS.md#which-model).

Each model's own license applies to its files. The individual licenses are in
[DETAILS's credits](DETAILS.md#credits-and-licenses) and in [NOTICE](../NOTICE).
