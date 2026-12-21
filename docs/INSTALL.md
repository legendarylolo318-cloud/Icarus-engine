<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Installing Icarus

Looking for the quick version? See the [README](../README.md#install). Building from source? See [COMPILE.md](COMPILE.md).

> **Jump to:** [Requirements](#what-you-need) · [Older CPUs (AVX only)](#a-cpu-without-avx2) · [Supported AMD GPUs](#amd-gpus) · [Linux Packages](#the-deb-and-rpm-packages) · [Setup Questions](#what-setup-asks) · [Everyday Use](#everyday-use) · [Podman](#podman) · [Windows](#windows)

> [!IMPORTANT]
> Download Icarus packages from **this repository's** [Releases](https://github.com/legendarylolo318-cloud/Icarus-engine/releases).
> Releases at `MistVVK/XeStrata` do not include the helper PC feature or Icarus changes.

---

## What you need

| Component | Requirement |
| --- | --- |
| **GPU** | Intel Arc (A or B series), AMD Radeon RDNA2+ ([list below](#amd-gpus)), or NVIDIA Pascal+. **12 GB+ VRAM recommended** (less works, just slower). |
| **CPU** | 64-bit x86 with **AVX2** (AVX-512 is used automatically when present). AVX-only CPUs work when [built from source](#a-cpu-without-avx2). |
| **RAM** | **32–62 GB** for most models ([MODELS.md](MODELS.md)). Sync-XS runs in 24 GB; largest models need 100 GB+. |
| **Disk** | **NVMe SSD**, 60–110 GB per model (up to 190 GB for the largest) plus ~5 GB for the draft layer. |
| **OS** | Linux (Fedora 44/45, Ubuntu 26.04, Arch, Debian unstable; or [Podman](#podman) / [source](COMPILE.md)). Windows 10/11 ([below](#windows)). WSL 2 may work. |
| **BIOS** | For discrete GPUs: **Above 4G Decoding** ON, **Re-Size BAR** ON, **CSM** OFF. |

<details>
<summary>Tested hardware &amp; GPU notes</summary>

- **Matrix engines:** Icarus automatically uses Intel XMX, AMD WMMA (RDNA3+), and NVIDIA Tensor Cores when present, falling back to slower kernels otherwise.
- **Tested GPUs:**
  - **Intel:** Arc Pro B70 (primary dev card), Arc A380 (arithmetic verified).
  - **NVIDIA:** RTX 4070, RTX 3070, RTX 3050 Laptop (Windows).
  - **AMD:** RX 9060 XT, RX 9070 XT (with helper PC).
- **Integrated graphics:** Work for starting and short prompts, but share RAM and usually lack XMX, so they are slow.
- **GPU naming:** `icarus check` and the Monitor show the product name from the PCI database.

</details>

---

## A CPU without AVX2

Older CPUs with **AVX but no AVX2** (Sandy Bridge / Ivy Bridge: 2nd & 3rd gen Core, Xeon E5 v1/v2) cannot run the prebuilt AVX2 packages. Build from source instead — `./setup.sh` detects the CPU and builds with `-DSTRATA_CPU_BASELINE=avx` automatically ([BUILD.md](BUILD.md)).

- **Works:** Models with a GPU, and helper PCs ([NET_EXPERTS.md](NET_EXPERTS.md)) with or without a GPU.
- **Does not work:** CPU-only models, and Qwen3.8-Flash-Next packs whose CPU kernels require AVX2 (`Q2_0` and canonical i-quant layers). Setup warns you if a model isn't supported.
- **Performance:** Memory bandwidth matters more than AVX2 (e.g., a quad-channel DDR3 Xeon E5-2620 v2 outperformed a dual-channel DDR4 AVX2 Xeon E3-1240 v5 as a helper).

---

## AMD GPUs

Icarus uses ROCm's `rocBLAS` and `hipBLASLt` on AMD GPUs, so support depends on what your distro's ROCm package includes:

| GPU | Architecture | Ubuntu 26.04 | Fedora 44/45 &amp; Windows |
| --- | --- | :-: | :-: |
| RX 6800 / 6900 | `gfx1030` | Yes | Yes |
| RX 6700 | `gfx1031` | No | Yes |
| Ryzen iGPU (RDNA2) | `gfx1035`, `gfx1036` | No | Yes |
| RX 7900 | `gfx1100` | Yes | Yes |
| RX 7800 / 7700 | `gfx1101` | Yes | Yes |
| RX 7600 | `gfx1102` | No | Yes |
| Ryzen iGPU (780M, etc.) | `gfx1103` | No | Yes |
| Ryzen AI iGPU | `gfx1150` | No | Yes |
| Ryzen AI Max iGPU | `gfx1151` | Yes | Yes |
| RX 9060 | `gfx1200` | Yes | Yes |
| RX 9070 | `gfx1201` | Yes | Yes |

- **RX 6700 / RX 7600 users:** Use **Fedora 44 or 45** (Ubuntu 26.04's `rocBLAS` omits them).
- **Not supported:** RX 6600 (`gfx1032`), RX 6500/6400 (`gfx1034`), and `gfx1152`/`gfx1153`.
- **AMD's official ROCm:** If installed under `/opt/rocm/core-<version>` with support for your GPU, setup uses it automatically.
- Run `icarus check` to see your GPU's `gfx` architecture.

---

## The deb and rpm packages

[Releases](https://github.com/legendarylolo318-cloud/Icarus-engine/releases) provide Fedora 44/45 `.rpm` packages and a portable `.tar.zst` archive for any Linux with glibc 2.43+ (Arch, Debian unstable, Ubuntu 26.04). Each supports Intel, AMD (RDNA2+), and NVIDIA (Turing+).

```bash
# Fedora 44 (for Fedora 45, use cuda13.5 and fc45)
sudo dnf install ./icarus-contrib-cuda13.4-<version>.fc44.x86_64.rpm

# Arch, Debian unstable, Ubuntu 26.04, and other distros (no sudo needed)
tar -xf icarus-contrib-cuda13.4-<version>-linux-x86_64.tar.zst
cd icarus-contrib-*/ && ./install.sh
```

Then run `icarus setup`. If a driver library or the `render` group is missing, it prints the exact command to fix it.

<details>
<summary>Other package variants (Ubuntu .deb, older NVIDIA Pascal/Volta, free-only)</summary>

Build these in a container from this repo ([BUILD.md](BUILD.md#the-deb-and-rpm-packages)):

| Your GPU | Ubuntu 26.04 | Fedora 44 / 45 |
| --- | --- | --- |
| Intel, AMD (RDNA2+), NVIDIA (Turing+) | `cuda13.1` | `cuda13.4` (44), `cuda13.5` (45) |
| Same + NVIDIA Pascal/Volta (GTX 10, P100, P40, V100) | `cuda12.4` | Build from [source](COMPILE.md) |
| Intel &amp; AMD, free software only | `free` | `free` |

Install only one variant at a time.

</details>

---

## What setup asks

`icarus setup` inspects your GPU, RAM, and CPU, then walks through a few questions. **Press Enter to accept the recommended default.**

| Question | What it controls |
| --- | --- |
| **Model &amp; size** | Which model to run ([MODELS.md](MODELS.md)) |
| **Context** | How much conversation history fits at once (suggested for your GPU) |
| **Images** | Whether the LLM can read uploaded pictures |
| **Image models** | Optional local image generators (~60 GB for the default 3, or none — [IMAGE.md](IMAGE.md)) |
| **Translation model** | Optional local translator ([TRANSLATE.md](TRANSLATE.md)) |
| **Experimental speed projection** | Off by default; changes model outputs ([read first](DETAILS.md#experimental-speed-projection-experimental-off-by-default)) |
| **Answer language** | Any language, or restrict output characters to one language |

> [!TIP]
> **First-run expectations:**
> - Model downloads (60–110 GB) resume automatically if interrupted.
> - First startup compiles GPU shaders and loads 23–50 GB into RAM — your PC may feel slow for 1–3 minutes. Wait for it to finish.
> - Once ready, the web UI opens at <http://127.0.0.1:8095>.

### Where files are stored (Linux)

| Data | Location |
| --- | --- |
| Model files | `~/.local/share/xestrata` *(override with `--data-dir`)* |
| Settings | `~/.config/xestrata` |
| Logs | `~/.local/state/xestrata` |

---

## Everyday use

| Task | Command |
| --- | --- |
| Start Icarus | `icarus` *(close window to stop)* |
| Run in background on login | `systemctl --user enable --now icarus` *(run `icarus` once first)* |
| Terminal chat | `icarus chat` |
| Multi-agent swarm ([SWARM.md](SWARM.md)) | `icarus chat --swarm 2 "a task"` |
| Monitor PC &amp; helper load | `icarus monitor` |
| Add a model / change settings | `icarus setup` *(alias: `icarus change`)* |
| Check GPUs &amp; drivers | `icarus check` |
| Tune engine to your PC (15–30 min) | `icarus calibrate` |
| Run benchmark (~40 min; stop Icarus first) | `icarus bench` ([BENCH.md](BENCH.md)) |

Starting `icarus` when it is already running simply connects to the existing server.

### Optional Desktop Window (`icarus-gui`)
Install `icarus-gui` (`sudo apt install ./icarus-gui_*.deb` or `sudo dnf install ./icarus-gui-*.rpm`) for a native GUI launcher (requires .NET 10; not available on distros without .NET 10). Everything works without it via terminal and browser.

### Updating, Swapping, and Uninstalling

- **Update:** Install the new package — model configs update on next start. *(Update checks to GitHub are off unless `XESTRATA_UPDATE_CHECK=1`.)*
- **Switch variant:** On Ubuntu, `sudo apt install` the new `.deb`. On Fedora: `sudo dnf swap icarus-contrib-cuda13.4 ./icarus-free-*.rpm`.
- **Uninstall completely:** Remove model data first (it shows sizes and asks for confirmation), then remove the package:
  ```bash
  icarus remove-data
  sudo apt purge icarus-contrib-cuda13.1     # Ubuntu
  sudo dnf remove icarus-contrib-cuda13.4    # Fedora
  ```

---

## Podman

Runs Icarus inside a rootless Fedora 45 container while keeping your models, settings, and logs on the host.

> [!IMPORTANT]
> Place the Fedora 45 `.rpm` (from [Releases](https://github.com/legendarylolo318-cloud/Icarus-engine/releases) or [built yourself](BUILD.md#the-deb-and-rpm-packages)) into `container/rpm/` before building.

```bash
cd container
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose

podman compose build
podman compose run --rm icarus setup
podman compose up -d          # opens http://127.0.0.1:8095
```

- **GPU flags:** Intel works out of the box. For AMD, add `-f compose.yaml -f compose.amd.yaml`. For NVIDIA, add `-f compose.yaml -f compose.nvidia.yaml` (requires NVIDIA Container Toolkit CDI; CUDA 13.4 only, so no Pascal/Volta).
- **Host requirement:** GPU driver installed and user in the `render` group (`sudo usermod -aG render $USER`).
- **Other commands:** Append any `icarus` command, e.g. `podman compose run --rm icarus bench`.
- **Updating:** Drop the new `.rpm` into `container/rpm/`, then run `podman compose build --pull --no-cache && podman compose up -d`.
- **Why `PODMAN_COMPOSE_PROVIDER`?** Prevents Docker's compose plugin from intercepting `podman compose`.

---

## Windows

> [!NOTE]
> Windows is not yet tested under Icarus's name and has no prebuilt release. Build the `.7z` archive yourself following [BUILD.md](BUILD.md#the-windows-7z).

### Quick Start
1. Extract the `.7z` archive into a folder of your choice.
2. Run `icarus.exe` — the GUI walks through GPU selection, model download, and startup.
3. For CLI usage, `icarus-cli.exe` mirrors Linux commands (`icarus-cli chat`, `icarus-cli monitor`, `icarus-cli helper`).

### Requirements &amp; Paths
- **Prerequisites:** [.NET 10 runtime](https://dotnet.microsoft.com/download/dotnet/10.0), [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), and current GPU drivers (AMD requires Adrenalin 26.5.1+).
- **GPUs:** Intel Arc, NVIDIA Pascal+, and AMD RDNA2+ (see the Fedora/Windows column in [AMD GPUs](#amd-gpus)).
- **Math libraries:** Optional libraries (oneMKL, cuBLAS/cuDNN, rocBLAS/hipBLASLt) aren't bundled; setup offers to install them via `pip` into the archive's `python\` folder.

| Data | Windows Location |
| --- | --- |
| Settings | `%APPDATA%\xestrata` |
| Logs &amp; state | `%LOCALAPPDATA%\xestrata` |
| Models | `%LOCALAPPDATA%\xestrata\data` |
| Math libraries | `<archive>\python\` |

- **Language:** Follows Windows display language (override with `icarus.exe --lang ja`).
- **GUI won't open?** Check `%LOCALAPPDATA%\xestrata\state\launcher.log`, or try `icarus.exe --software-render`.
- **Updating:** Extract the new `.7z` to a fresh folder and run `icarus.exe` — settings and models carry over.
