<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
<p align="center">
  <img src="docs/assets/banner.jpg" alt="Icarus: The Fall of Icarus by Peter Paul Rubens" width="100%">
</p>

<h1 align="center">Icarus</h1>

<p align="center">
  <b>Run massive local AI models by pooling two PCs over Ethernet.</b>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#add-helper-pcs">Helper PCs</a> ·
  <a href="#speeds">Speeds</a> ·
  <a href="docs/MODELS.md">Models</a> ·
  <a href="docs/README.md">Docs</a>
</p>

<p align="center">
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Docs-read_the_guides-FFD93D?style=for-the-badge" alt="Documentation"></a>
  <a href="COPYING.LESSER"><img src="https://img.shields.io/badge/License-LGPL_3.0+-green?style=for-the-badge" alt="License: LGPL 3.0 or later"></a>
  <a href="https://github.com/MistVVK/XeStrata"><img src="https://img.shields.io/badge/Built_on-XeStrata-blueviolet?style=for-the-badge" alt="Built on XeStrata"></a>
  <a href="https://github.com/Niko1221/Strata"><img src="https://img.shields.io/badge/Original-Strata-CD7F32?style=for-the-badge" alt="Original engine: Strata"></a>
</p>

---

Have a spare laptop or desktop sitting around? Plug it into your main PC with an Ethernet cable and run 100B+ models together — or run smaller models on a single machine. *Mold your own set of wings.*

<p align="center">
  <img src="docs/assets/screenshots/chat-thinking.png" alt="Icarus browser chat running Qwen4-35B-A3B at 75 tok/s" width="49%">
  <img src="docs/assets/screenshots/setup-wizard.png" alt="Icarus first-run browser setup wizard" width="49%">
</p>

- **Pool two PCs automatically:** Your helper PC holds and computes overflow experts over an encrypted TLS 1.3 link. If it disconnects, your main PC keeps going.
- **Works with your GPU:** Intel Arc, AMD Radeon (RDNA2+), and NVIDIA. Multiple GPUs in one PC are used automatically.
- **Ready out of the box:** Built-in web chat, terminal chat, vision, OpenAI (`/v1`) &amp; Anthropic (`/v1/messages`) APIs, plus [image generation](docs/IMAGE.md) and [multi-agent swarms](docs/SWARM.md).

> [!NOTE]
> Early software — two-PC mode is tested on Linux (AMD &amp; NVIDIA GPUs). Windows support is experimental.

---

## Install

Needs a current Linux distro (**Fedora 44/45, Arch, Debian unstable, or Ubuntu 26.04+**).

**From a release** *(recommended — download from [Releases](../../releases)):*

```bash
# Fedora 44 (use cuda13.5 / fc45 on Fedora 45)
sudo dnf install ./icarus-contrib-cuda13.4-<version>.fc44.x86_64.rpm

# Arch, Debian, Ubuntu & others (no sudo needed)
tar -xf icarus-contrib-cuda13.4-<version>-linux-x86_64.tar.zst && cd icarus-contrib-*/ && ./install.sh
```

## Building from Source
See [Compile Icarus from Source](docs/COMPILE.md)

## Usage
Starting in router mode (Default)
``` bash
./setup.sh # first run creates .venv; afterwards .venv/bin/python setup.py works too
```
Or start with a model
``` bash
./setup.sh --gguf /path/to/model.gguf # or .venv/bin/python setup.py --gguf /path/to/model.gguf
```
Model options will be available in the terminal or can be customized before hand with flags

- OpenAI-compatible API: `http://127.0.0.1:8095/v1` · Anthropic API: `http://127.0.0.1:8095/v1/messages`
- Useful commands: `setup.sh --models-dir`, `setup.sh --check`, `setup.sh --gpu --gpus`, `setup.sh --inspect`, `setup.sh --setup`, `setup.sh --calibrate`

## Updating
Simply run:
``` bash
./update.sh
```
Alternatively if updating manually, git pull latest commit, and follow build instructions in [Compile Icarus from Source](https://github.com/legendarylolo318-cloud/Icarus-engine/blob/main/docs/COMPILE.md)

---
## Add Helper PCs

Helper PCs need **no model files** — just a wired Ethernet connection.
### 1. On the helper PC
Start Icarus, open the web UI, go to the "Monitor" tab, change role to "Helper" if not already set, and click "Show pairing code".  
From the terminal:
```bash
./setup.sh helper
```
<details>
<summary>Custom path for the streamed cache over network</summary>

### Edit the systemd service and set a custom cache location

`systemctl --user edit` opens an override file (`~/.config/systemd/user/icarus-helper.service.d/override.conf`), which sits on top of the unit setup wrote — don't edit the unit file itself. Paste this into the override, copying the full command from `systemctl --user cat icarus-helper.service` (the empty `ExecStart=` line clears the inherited one, then the new line replaces it with `--cache` added):

```ini
[Service]
ExecStart=
ExecStart=<full existing command> "--cache" "/path/to/exact/cache"
```

Then reload and restart:
```bash
systemctl --user daemon-reload && systemctl --user restart icarus-helper.service
```
</details>

### 2. On your main PC (enter the pairing code shown on the helper)
In the web UI, go to the "Monitor" tab, make sure role is set to "Main", press "Scan LAN" to scan for PC on network and select discovered IP:PORT address. If you know the IP:PORT for the helper already it can be entered into the respective box manually. Paste the pairing code from the helper pc into the respective box and helper pc should be paired.  
From the terminal:
```
./setup.sh --pair-helper HOST[:PORT]
```

**Using multiple helpers (up to 8):** Run `icarus helper` on each extra PC, pair each one from the main PC with `icarus pair <IP>`, and list them comma-separated in your engine flags (or model config `"args"`):

```bash
--net-experts 192.168.1.20:5555,192.168.1.21:5555,192.168.1.22:5555
```

*(Earlier helpers get the most-used experts; if one drops, the rest keep running.)* You can also pair and monitor helpers from the browser's **Monitor** tab. See [NET_EXPERTS.md](docs/NET_EXPERTS.md) for details.

---

## Speeds

Measured on a desktop (**RX 9070 XT 16 GB**, 31 GB RAM) + laptop helper (**RTX 4060 8 GB**, 15 GB RAM) over 1 GbE:

| Model | Size | Speed |
| --- | --- | ---: |
| **Qwen4-35B-A3B** | `UD-Q4_K_XL` / `UD-Q8_K_XL` | **95** / **74 tok/s** |
| **Qwen3.8-Flash-Next (125B)** | `UD-IQ4_XS` (94 GB) | **43 tok/s** |
| **Ornith-1.5-122B** | `UD-IQ3_XXS` (50 GB) | **36 tok/s** |

Also supports **Sync-XS**, **Ornith-1.5-35B**, **Inkling-2-Mini**, **NemoChonk-Nano-95B-A7B**, **DeepSeek-V4.1-Flash**, and **Muse-Glimmer-1.5-30B** ([all models →](docs/MODELS.md)).

---

## What You Need

- **OS:** Linux (64-bit, AVX2 CPU; AVX-only works built from source)
- **GPU:** Intel Arc, AMD RDNA2+, or NVIDIA (12 GB+ VRAM recommended)
- **Memory &amp; Disk:** 32 GB+ RAM and an NVMe SSD for large models
- **Second PC *(optional)*:** Wired Gigabit Ethernet (Wi-Fi is much slower)

Full hardware matrix &amp; Podman/Windows notes: [INSTALL.md](docs/INSTALL.md).

---

## Documentation

Browse the **[Documentation Hub](docs/README.md)**, or jump straight to:

- [Install &amp; Requirements](docs/INSTALL.md) · [Compile from Source](docs/COMPILE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Models &amp; Sizes](docs/MODELS.md) · [Second PC (Helper)](docs/NET_EXPERTS.md) · [Multi-GPU](docs/MULTIGPU.md) · [Swarm Mode](docs/SWARM.md)
- [Images](docs/IMAGE.md) · [Translation](docs/TRANSLATE.md) · [Technical Reference](docs/DETAILS.md) · [Contributing](CONTRIBUTING.md)

---

## Credits &amp; License

Icarus is a fork of **[XeStrata](https://github.com/MistVVK/XeStrata)** (by MistVVK &amp; contributors), which is built on **[Strata](https://github.com/Niko1221/Strata)** (by Niko1221 &amp; contributors), alongside **llama.cpp / ggml**, **oneMath**, and **intel/llvm** ([NOTICE](NOTICE)). Banner: *The Fall of Icarus* by Peter Paul Rubens (1636, public domain). Please report Icarus bugs here, not upstream.

Licensed under the **[GNU LGPL v3 or later](COPYING.LESSER)** (upstream Strata &amp; ggml code stays MIT).
