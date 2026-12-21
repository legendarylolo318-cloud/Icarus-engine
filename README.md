<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
<p align="center">
  <img src="docs/assets/banner.jpg" alt="Icarus: big models on two PCs. The Fall of Icarus by Peter Paul Rubens" width="100%">
</p>

<h1 align="center">Icarus</h1>

<p align="center">
  <b>Run AI models that are too big for one PC — by adding a second one.</b>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#add-a-second-pc">Add a Second PC</a> ·
  <a href="#models--speeds">Models &amp; Speeds</a> ·
  <a href="#what-you-need">Requirements</a> ·
  <a href="#use-it">Use It</a> ·
  <a href="docs/README.md">Docs</a>
</p>

<p align="center">
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Docs-read_the_guides-FFD93D?style=for-the-badge" alt="Documentation"></a>
  <a href="COPYING.LESSER"><img src="https://img.shields.io/badge/License-LGPL_3.0+-green?style=for-the-badge" alt="License: LGPL 3.0 or later"></a>
  <a href="https://github.com/MistVVK/XeStrata"><img src="https://img.shields.io/badge/Built_on-XeStrata-blueviolet?style=for-the-badge" alt="Built on XeStrata"></a>
  <a href="https://github.com/Niko1221/Strata"><img src="https://img.shields.io/badge/Original_engine-Strata-CD7F32?style=for-the-badge" alt="Original engine: Strata"></a>
</p>

---

Connect a spare PC or laptop over an Ethernet cable to pool its RAM and GPU with your main machine. Chat in the browser or terminal, or plug in your coding agent — or run on a single PC for models that already fit. *Mold your own set of wings.*

Icarus is a fork of [XeStrata](https://github.com/MistVVK/XeStrata), which ports [Strata](https://github.com/Niko1221/Strata) to Intel, AMD, and NVIDIA GPUs ([credits](#credits)).

> [!WARNING]
> **Early software.** Two-PC inference works on the tested setups below, but has not been verified across every hardware combination.

### Highlights

| | |
| --- | --- |
| **Two PCs, one model** | A spare PC over Ethernet holds and computes overflow experts. One PC is enough for smaller models. |
| **Encrypted &amp; private** | Helper connections use TLS 1.3 and one-time pairing codes — only paired machines can connect. |
| **Fault-tolerant** | If the helper disconnects mid-reply, the main PC finishes on its own (more slowly) and reconnects automatically. |
| **Chat, vision &amp; agents** | Built-in web UI, terminal chat, image reading, and OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) APIs. |
| **Beyond text** | [Generate images](docs/IMAGE.md), [translate locally](docs/TRANSLATE.md), train LoRAs, and upscale video. |

<p align="center">
  <img src="docs/assets/screenshots/chat-thinking.png" alt="The browser app: a Qwen4-35B-A3B answer at 75 tok/s, with the Thinking level chosen in the message box" width="49%">
  <img src="docs/assets/screenshots/setup-wizard.png" alt="The first-run setup wizard in the browser app" width="49%">
</p>

---

## Install

Requires a current Linux distribution: **Fedora 44/45, Arch, Debian unstable, Ubuntu 26.04, or newer** (glibc 2.43+).

### Option 1: From a Release (Recommended)

Download from [Releases](../../releases) and verify with `sha256sum -c SHA256SUMS --ignore-missing`. One package supports AMD, Intel, and NVIDIA GPUs.

- **Fedora 44 / 45:**
  ```bash
  sudo dnf install ./icarus-contrib-cuda13.4-<version>.fc44.x86_64.rpm   # Fedora 45: cuda13.5, fc45
  ```
- **Arch, Debian unstable, Ubuntu 26.04 &amp; others** *(no root required)*:
  ```bash
  tar -xf icarus-contrib-cuda13.4-<version>-linux-x86_64.tar.zst
  cd icarus-contrib-*/ && ./install.sh
  ```

Then run `icarus` to open the browser setup wizard.

### Option 2: Build from Source

Use this for Debian 13, older NVIDIA cards (GTX 10 / V100), AVX-only CPUs, or the latest code. Setup handles installing build dependencies and compiling automatically (~20–40 min on first build; full walkthrough in [COMPILE.md](docs/COMPILE.md)).

```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
./setup.sh
```

> [!TIP]
> Prefer the terminal over the browser wizard? Run `icarus --cli-install` (or `icarus --setup`) and press **Enter** to accept the recommended defaults. After first setup, `icarus` works from any folder.

### Common Commands

| Command | What it does |
| --- | --- |
| `icarus` | Start Icarus (or run first-time setup) |
| `icarus change` | Add a model or change settings |
| `icarus add FILE` | Install a local GGUF model (file or folder) |
| `icarus --inspect FILE` | Check if Icarus supports a GGUF file (reads headers only) |
| `icarus helper` | Turn this PC into a helper and display its pairing code |
| `icarus connect [IP]` | Pair and connect this PC to a helper |
| `icarus share` | Expose Icarus on your LAN with an auto-generated API key |
| `icarus chat` | Chat in the terminal (`--swarm N` for multi-agent swarms) |
| `icarus monitor` | Watch live CPU/RAM/GPU stats for main &amp; helper PCs |
| `icarus help` | Show commands (`icarus --help` lists every flag) |

More options (Podman, Windows, optional `icarus-gui` desktop window): [INSTALL.md](docs/INSTALL.md).

---

## Add a Second PC

The helper PC needs **no model files** — it only lends its RAM and GPU over Ethernet.

**1. On the helper PC** — start the service and get a one-time pairing code:
```bash
./setup.sh helper      # from source the first time; afterward just: icarus helper
```
*(From the portable archive, `./install.sh --helper` does the same. If a firewall is active, run the port `5555` command it prints.)*

**2. On the main PC** — connect and enter the code:
```bash
icarus connect                    # auto-finds the helper on your LAN
# or specify its IP directly:
icarus connect 192.168.1.20
```

From then on, Icarus counts both PCs' memory, recommends models that fit, and uses the helper automatically (skipping it when a model fits and runs faster locally).

> [!TIP]
> **Prefer the browser UI?** Open the **Monitor** tab's **Helper PC** card to start/stop the helper service, view pairing codes, **Scan LAN**, or **Pair**.
>
> **Have a second GPU in the same PC?** Setup detects and uses it automatically (even mixed vendors with the `contrib` build). Full details: [NET_EXPERTS.md](docs/NET_EXPERTS.md) and [MULTIGPU.md](docs/MULTIGPU.md).

---

## Models &amp; Speeds

**Not sure what to pick?** Press **Enter** during setup — it automatically picks the best model that fits your RAM, VRAM, and helper PC.

### Popular Choices

| Model | Best for |
| --- | --- |
| **Qwen4-35B-A3B** | Fast everyday driver (24–45 GB RAM + VRAM, with MTP drafting &amp; vision) |
| **Qwen3.8-Flash-Next (125B)** | Strongest answers (32 GB+ RAM, or two PCs) |
| **Sync-XS (125B)** | Running a 125B model on 24 GB RAM |
| **Ornith-1.5 (35B / 122B)** | Fast MoE with vision &amp; 262K context |
| **Inkling-2-Mini**, **SenseNova-Loop-9B** | Single 12–24 GB GPU |
| **Qwen3.5 2B** | Small GPU or CPU-only |
| **Local GGUFs (`icarus add`)** | Also supports **NemoChonk-Nano-95B-A7B**, **DeepSeek-V4.1-Flash**, **Muse-Glimmer-1.5-30B**, and more |

Full model tables and sizes: [MODELS.md](docs/MODELS.md).

### Measured Two-PC Speeds

Decode speed (tokens/s) on a desktop (**RX 9070 XT 16 GB**, 31 GB RAM, Core Ultra 7 270K Plus) + laptop helper (**RTX 4060 8 GB**, ~15 GB RAM, i7-13620H) over 1 GbE:

| Model | Quantization | Speed |
| --- | --- | ---: |
| **Qwen4-35B-A3B** *(warm, MTP)* | `UD-Q4_K_XL` / `UD-Q8_K_XL` | **95** / **74 tok/s** |
| **Qwen3.8-Flash-Next (125B)** | `UD-IQ4_XS` (94 GB) | **43 tok/s** |
| **Ornith-1.5-122B** *(`--gguf`)* | `UD-IQ3_XXS` (50 GB) | **36 tok/s** |

---

## What You Need

| Component | Main PC | Helper PC *(optional)* |
| --- | --- | --- |
| **OS** | Linux | Linux with `systemd` |
| **GPU** | Intel Arc, AMD RDNA2+, or NVIDIA (12 GB+ VRAM recommended) | Optional (VRAM is used if present) |
| **CPU** | 64-bit x86 with AVX2 *(AVX-only works built from source)* | Same |
| **RAM** | 32 GB+ for large models | More is better |
| **Disk** | NVMe SSD, 60–110 GB per model | Up to 64 GB for expert cache (default) |
| **Network** | Wired Gigabit Ethernet (not Wi-Fi) | Same |

Full requirements and supported AMD GPUs: [INSTALL.md](docs/INSTALL.md).

<details>
<summary>Tested two-PC hardware matrix</summary>

| | Main PC | Helper PC |
| --- | --- | --- |
| **AMD GPU** | RX 9070 XT | RX 7800 XT |
| **NVIDIA GPU** | RTX 3060 Ti | RTX 4060 Laptop |
| **Intel GPU** | Not yet tested | Not yet tested |
| **AMD CPU** | Ryzen 7 5700G | Not yet tested |
| **Windows** | Not yet working | Not yet working |
| **2nd GPU in same PC** | Not yet tested | RX 7800 XT + RTX 3060 Ti |
| **2+ helper PCs** | Not yet tested | — |

*(Single-PC XeStrata has been tested on Intel Arc, AMD, and NVIDIA GPUs.)*

</details>

---

## Use It

Default address is `http://127.0.0.1:8095` (change with `--host` / `--port`):

- **Web UI:** Open <http://127.0.0.1:8095> for chat, thinking-level controls, model management (**Models** tab), and live system stats (**Monitor** tab).
- **Coding agents &amp; apps:** Point any OpenAI-compatible client to `http://127.0.0.1:8095/v1` (any API key/model name), or Anthropic-compatible clients to `/v1/messages`.
- **Phone / other devices:** Run `icarus share` and open the URL + key it prints.
- **Multi-agent swarm:** Run parallel agents of the same model with `icarus chat --swarm 2 "a task"` ([SWARM.md](docs/SWARM.md)).
- **Live monitoring:** Use the browser **Monitor** tab, `icarus monitor`, or `icarus helper status` on a helper.

Something not working? See [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

---

## How It Works

Mixture-of-Experts (MoE) models are made of hundreds of small specialist networks ("experts"), and each token only activates a handful of them:

1. Your **main GPU** keeps the most frequently used experts; **system RAM** holds the next tier.
2. The **helper PC** holds the remaining experts that would otherwise stall on slow SSD reads.
3. Each PC computes its own experts locally, so only tiny activation vectors cross the Ethernet cable.
4. A small **draft model** (MTP / DFlash2) guesses upcoming tokens and the main model verifies them in parallel — speeding up replies without changing the answer.

Deep dive: [DETAILS.md](docs/DETAILS.md#how-it-works).

---

## Documentation

Browse the full [Documentation Hub](docs/README.md), or jump straight to a guide:

| Guide | What's inside |
| --- | --- |
| [INSTALL.md](docs/INSTALL.md) | Requirements, AMD GPU matrix, Linux packages, Podman, Windows |
| [COMPILE.md](docs/COMPILE.md) | Step-by-step source build for main &amp; helper PCs |
| [NET_EXPERTS.md](docs/NET_EXPERTS.md) | Second PC (helper) setup, security, and tuning |
| [MODELS.md](docs/MODELS.md) | Qwen4-35B-A3B, Ornith-1.5, and Qwen3.8-Flash-Next sizes &amp; speeds |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Quick fixes for common issues |
| [DETAILS.md](docs/DETAILS.md) | Full reference: every flag, API endpoint, and engine detail |
| [IMAGE.md](docs/IMAGE.md) · [TRANSLATE.md](docs/TRANSLATE.md) · [LORA_TRAIN.md](docs/LORA_TRAIN.md) | Image generation, local translation, and LoRA training |
| [MULTIGPU.md](docs/MULTIGPU.md) · [BATCHING.md](docs/BATCHING.md) · [SWARM.md](docs/SWARM.md) | Multi-GPU, parallel slots, and multi-agent swarms |
| [BUILD.md](docs/BUILD.md) · [CONTRIBUTING.md](CONTRIBUTING.md) | Manual builds, packaging, and developer guidelines |

---

## Credits

Icarus builds on the work of others:

- **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and contributors — the original engine.
- **[XeStrata](https://github.com/MistVVK/XeStrata)** by MistVVK and contributors — the Intel/AMD/NVIDIA SYCL port, image engine, setup, and UI (forked 2026-11-30).
- **llama.cpp / ggml, oneMath, intel/llvm** and others — see [third_party](third_party/main/README.md) and [NOTICE](NOTICE).
- **Banner art:** *The Fall of Icarus* by Peter Paul Rubens (1636, public domain).
- **Model authors:** Listed in [MODELS.md](docs/MODELS.md) and [DETAILS.md](docs/DETAILS.md#credits-and-licenses).

*Neither Strata nor XeStrata is responsible for Icarus — please open Icarus issues in this repository.*

### What Icarus Adds
- Encrypted, paired **helper PC** offloading (`icarus helper` / `icarus connect`) with `--keep-gpu` VRAM retention across reconnects and automatic role/placement balancing
- Browser **first-run setup wizard**, router mode, and **Monitor** tab helper management
- User-local portable installer (no root required)
- AVX1 CPU support (built from source) and AMD low-RAM stall fixes
- Support for newer GGUF models including **NemoChonk-Nano-95B-A7B**, **DeepSeek-V4.1-Flash**, and **Muse-Glimmer-1.5-30B**

---

## License

Free software under the [GNU LGPL v3 or later](COPYING.LESSER). Code from Strata and ggml / llama.cpp remains under MIT, and other components keep their own licenses; see [NOTICE](NOTICE) for full notices and the GPL §7 linking exception for GPU vendor libraries. Each model carries its own license.
