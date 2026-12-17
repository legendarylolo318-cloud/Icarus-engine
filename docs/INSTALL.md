<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Installing Icarus: the details

The short way is in the [README](../README.md#install), and compiling it yourself is in [COMPILE](COMPILE.md). This page
has the rest: the full requirements, which AMD GPUs work, the packages, Podman and Windows.

> [!IMPORTANT]
> Take Icarus's packages from this repository's [releases](https://github.com/legendarylolo318-cloud/Icarus-engine/releases).
> The releases at MistVVK/XeStrata are XeStrata's: they have no helper PC and none of Icarus's changes.

## What you need

| | |
| --- | --- |
| GPU | Intel Arc (A or B series), AMD Radeon RDNA2 or later ([which ones](#amd-gpus)), or NVIDIA Pascal or later. 12 GB of VRAM or more is best; less works, more slowly. |
| CPU | x86-64 with AVX2. With AVX-512 (F, BW, VL, VNNI, VBMI) the processor's part uses it. A CPU with AVX but no AVX2 ([below](#a-cpu-without-avx2)) works when built from the source. |
| RAM | Usually 32 to 62 GB, by model ([MODELS](MODELS.md)). Sync-XS needs 24 GB; the largest sizes 100 GB or more. |
| Disk | 60 to 110 GB for a model (up to 190 GB for the largest), about 5 GB more for the draft layer. Use an NVMe SSD. |
| System | Linux: packages for Ubuntu 26.04 and Fedora 44 and 45; [Podman](#podman) or [the source](COMPILE.md) elsewhere. Windows 10 and 11 ([Windows](#windows)). WSL 2 may work. |
| BIOS | For a graphics card: Above 4G Decoding and Re-Size BAR on, CSM off. |

**Good to know:**

- **Matrix engines:** Icarus uses Intel's XMX, AMD's WMMA (RDNA3 and later) and NVIDIA's tensor cores. A GPU without them
  still works, with slower instructions. Icarus picks by what the GPU reports.
- **GPUs checked:**
  - Intel: Arc Pro B70 (development), Arc A380 (the arithmetic only).
  - NVIDIA: RTX 4070, RTX 3070, RTX 3050 Laptop (Windows).
  - AMD: RX 9060 XT, and with a helper PC the RX 9070 XT.
  - Smaller cards are simulated by limiting the B70's memory and turning off its XMX.
- **The processor's own graphics** work up to starting and reading a prompt. They share the RAM and most have no XMX, so
  they are slow.
- **The GPU's name** in `icarus --check` and the Monitor is the product name from the PCI database.

## A CPU without AVX2

Sandy Bridge and Ivy Bridge processors (the Xeon E5 v1 and v2, the 2nd and 3rd generation Core) have AVX but not AVX2.
The packages are built for AVX2 and stop on such a CPU, saying so; build from the source instead.
`./setup.sh` sees the CPU and builds Icarus for AVX by itself (`-DSTRATA_CPU_BASELINE=avx`, [BUILD](BUILD.md)).

- **What runs:** the models with a GPU, and a helper PC ([NET_EXPERTS](NET_EXPERTS.md)) with or without one.
  The CPU's share of the experts runs on ggml-cpu's AVX code, which reads the same weights; on a CPU with AVX2 the
  same rows round a little differently (no fused multiply-add), as the rows of a GPU and a CPU already do.
- **What does not:** Qwen3.8-Flash-Next's packs whose CPU kernels exist for AVX2 only (Q2_0, and the canonical layers
  of its i-quants), and the models without a GPU (the CPU alone needs AVX2). Setup and the engine say so.
- **Speed:** it depends on the memory more than on AVX2. A 6-core Xeon E5-2620 v2 with four channels of DDR3 computed
  eight Q4_K experts as a helper in 1.4 ms, a 4-core Xeon E3-1240 v5 with AVX2 and two channels of DDR4 in 1.8 ms.

## AMD GPUs

On AMD GPUs, part of the work runs in ROCm's rocBLAS and hipBLASLt libraries. So Icarus runs only on the GPUs your
distribution's rocBLAS supports:

| GPU | gfx | Ubuntu 26.04 | Fedora 44 / 45 and Windows |
| --- | --- | :-: | :-: |
| RX 6800 / 6900 | gfx1030 | yes | yes |
| RX 6700 | gfx1031 | no | yes |
| Ryzen integrated graphics (RDNA2) | gfx1035, gfx1036 | no | yes |
| RX 7900 | gfx1100 | yes | yes |
| RX 7800 / 7700 | gfx1101 | yes | yes |
| RX 7600 | gfx1102 | no | yes |
| Ryzen integrated graphics (780M and others) | gfx1103 | no | yes |
| Ryzen AI integrated graphics | gfx1150 | no | yes |
| Ryzen AI Max integrated graphics | gfx1151 | yes | yes |
| RX 9060 | gfx1200 | yes | yes |
| RX 9070 | gfx1201 | yes | yes |

- **RX 6700 or RX 7600: use Fedora 44 or 45.** Ubuntu 26.04's rocBLAS has no code for them.
- **Not supported:** the RX 6600 (gfx1032) and RX 6500 / 6400 (gfx1034), in neither distribution. Also gfx1152 and
  gfx1153 (some Ryzen AI graphics): Fedora's rocBLAS has them, but the compiler Icarus uses does not.
- **AMD's own ROCm:** if it is installed (`/opt/rocm/core-<version>`) and has what your GPU needs, setup uses it instead of
  the distribution's.
- `icarus --check` shows your GPU's gfx after its name.
- The table follows Ubuntu 26.04's ROCm 7.1 and Fedora 44's 7.1 and 45's 7.2. Of these, the RX 9060 XT and RX 9070 XT have
  been run.

## The deb and rpm packages

The [releases](https://github.com/legendarylolo318-cloud/Icarus-engine/releases) have Fedora 44 and 45 rpms and a
portable archive for other distributions with glibc 2.43 or later (Arch, Debian unstable, Ubuntu 26.04). Each runs on
Intel, AMD (RDNA2 or later) and NVIDIA (Turing or later) GPUs.

```bash
sudo dnf install ./icarus-contrib-cuda13.4-<version>.fc44.x86_64.rpm    # Fedora 44 (45: cuda13.5, fc45)
tar -xf icarus-contrib-cuda13.4-<version>-linux-x86_64.tar.zst && cd icarus-contrib-*/ && ./install.sh   # others
```

Other variants (Ubuntu's deb, NVIDIA Pascal or Volta with CUDA 12.4, free software only) are built in a container from
this repository ([BUILD](BUILD.md#the-deb-and-rpm-packages)):

| Your GPU | Ubuntu 26.04 | Fedora 44 / 45 |
| --- | --- | --- |
| Intel, AMD (RDNA2 or later), NVIDIA (Turing or later) | `cuda13.1` | `cuda13.4` (44), `cuda13.5` (45) |
| The same, plus NVIDIA Pascal or Volta (GTX 10 series, P100, P40, V100) | `cuda12.4` | none: [compile it](COMPILE.md) |
| Intel and AMD, free software only | `free` | `free` |

Install one package at a time. Then run `icarus --setup`: if a GPU library or the render group is missing, it prints the
command that fixes it.

## What setup asks

`icarus --setup` checks the GPU, RAM and CPU, then asks a few questions. Enter takes the recommended answer.

| Question | What it means |
| --- | --- |
| The model and its size | which model to run ([Choosing a model](../README.md#choosing-a-model)) |
| The context | how much text the model keeps in mind at once; it suggests one for your GPU |
| Images | whether the model should also read pictures |
| Image models | which picture-making models to install: three by default (about 60 GB), or none ([IMAGE](IMAGE.md)) |
| Translation model | auto by default, by your RAM, or none ([TRANSLATE](TRANSLATE.md)) |
| Experimental speed projection | changes how the model answers; off by default ([read first](DETAILS.md#experimental-speed-projection-experimental-off-by-default)) |
| The answers' language | Any, or one language whose answers keep other languages' characters out |

If the driver is old, or a speed-up can be installed (oneMKL, cuBLAS, cuDNN), setup says so and shows the command. Then it
downloads the model, starts it and opens <http://127.0.0.1:8095>.

**The first time:**

- The download (60 to 110 GB) takes a while. If you stop it, the next run continues.
- The driver compiles the GPU code on first use, so setup ends by running the model once.
- Starting reads 23 to 50 GB into RAM. The PC can be slow for 1 to 3 minutes. Don't close the window; wait.

**Where things go:**

| What | Where |
| --- | --- |
| Model files | `~/.local/share/xestrata` (choose another place with `--data-dir`) |
| Settings | `~/.config/xestrata` |
| Logs | `~/.local/state/xestrata` |

## Everyday use

| To | Run |
| --- | --- |
| Start the model | `icarus` (close its window to stop it) |
| Keep it running while you're logged in | `systemctl --user enable --now icarus` (set it up with `icarus` once first) |
| Chat in the terminal | `icarus chat` |
| Several agents of the model at once ([SWARM](SWARM.md)) | `icarus chat --swarm 2 "a task"` |
| Watch the load of this PC and its helpers | `icarus monitor` |
| Add a model or change settings | `icarus change` |
| Tune the engine to this PC (15 to 30 minutes) | `icarus --calibrate` |
| Measure the speed (about 40 minutes; stop Icarus first) | `icarus --bench` ([BENCH](BENCH.md)) |

Starting a model that is already running starts no second server: it connects to the running one. `--bench` writes its
record to the data folder's `records/` and sends nothing anywhere.

**The window (optional):** the `icarus-gui` package installs, starts and sets up the models in a window. Install it with
`sudo apt install ./icarus-gui_*.deb` or `sudo dnf install ./icarus-gui-*.rpm` (it brings the distribution's .NET 10),
then run `icarus gui` or open Icarus from the menu. Everything also works without it, from a terminal and the browser.
A distribution without .NET 10 (Debian, for example) has no window.

**Updating:** build and install the new package. The model's settings are updated at the next start. The update check
(it asks Icarus's GitHub for a newer release) is off unless `XESTRATA_UPDATE_CHECK=1` is set.

**Changing the package:** on Ubuntu, `sudo apt install` the other one and it replaces the first. On Fedora, swap them:
`sudo dnf swap icarus-contrib-cuda13.4 ./icarus-free-*.rpm`.

**Removing it:** first delete the model files, settings and logs (it shows their sizes and asks), then the package.
Without the first step, they stay in your home folder.

```bash
icarus --remove-data
sudo apt purge icarus-contrib-cuda13.1     # Ubuntu: the package you installed
sudo dnf remove icarus-contrib-cuda13.4    # Fedora: the same
```

## Podman

Only Podman and podman-compose go on the host. Icarus runs in a rootless Fedora 45 container.

> [!IMPORTANT]
> Put Icarus's Fedora 45 rpm (from the [releases](https://github.com/legendarylolo318-cloud/Icarus-engine/releases), or
> built as [BUILD](BUILD.md#the-deb-and-rpm-packages) says) in `container/rpm/`. Without it, the image's build stops and
> says so.

```bash
cd container                                 # in Icarus's folder, with the rpm in container/rpm/
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose build                         # builds the image
podman compose run --rm icarus --setup       # answer the questions; it downloads the model
podman compose up -d                         # http://127.0.0.1:8095 (podman compose down stops it)
```

- **The GPU:** Intel works as it is. For AMD, add `-f compose.yaml -f compose.amd.yaml` after `podman compose`; for NVIDIA,
  `-f compose.yaml -f compose.nvidia.yaml`. NVIDIA also needs the NVIDIA Container Toolkit's CDI file on the host
  ([BUILD](BUILD.md#podman)). The container has CUDA 13.4, so Pascal and Volta cards are not used.
- **The host needs** the GPU's driver, and your user in the render group: `sudo usermod -aG render $USER`.
- **Your files** (settings, logs, models) stay on the host, in the same places as with the packages. So the packages and
  the container can replace each other.
- **Other commands:** put what you'd type after `icarus` at the end, as in `podman compose run --rm icarus --bench`.
- **Updating:** put the new rpm into `container/rpm/`, then `podman compose build --pull --no-cache` and
  `podman compose up -d`.
- **Why the variable:** `PODMAN_COMPOSE_PROVIDER` makes `podman compose` use podman-compose. If Docker's compose plugin is
  installed, it would be used instead and would need Podman's API socket.

## Windows

> [!NOTE]
> Windows is not checked under Icarus's name yet. There is no download: build the 7z yourself
> ([BUILD](BUILD.md#the-windows-7z)).

1. Unpack the 7z you built into a folder of your choice.
2. Start `icarus.exe`. It takes you through choosing the GPU and the model, the download and the start.

Everything setup can do is in the window, including tuning, speed tests, removing the data and installing your own GGUF
files ("Install from files on this PC"). In a console, `icarus-cli.exe` works like `icarus` on Linux (`icarus-cli chat`,
`icarus-cli monitor`, `icarus-cli images`, `icarus-cli gui`).

**As a helper PC:** `icarus-cli helper` turns this PC into another PC's helper ([NET_EXPERTS](NET_EXPERTS.md)); it
starts again by itself when you log in.

**What it needs:** the [.NET 10 runtime](https://dotnet.microsoft.com/download/dotnet/10.0), the
[Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and the GPU's driver.

**GPUs:**

- Intel.
- NVIDIA, Pascal and later.
- AMD RDNA2 and later, as in the "Fedora 44 / 45 and Windows" column [above](#amd-gpus), with Adrenalin 26.5.1 or later.

**Math libraries:** Intel's oneMKL, NVIDIA's cuBLAS and cuDNN, and AMD's rocBLAS and hipBLASLt are not in the 7z. Where
they're missing, setup offers to install them with `pip` into the 7z's Python. Without them, Icarus's own kernels do the
work.

**Where things go:**

| What | Where |
| --- | --- |
| Settings | `%APPDATA%\xestrata` |
| Logs and the rest | `%LOCALAPPDATA%\xestrata` |
| Models | `%LOCALAPPDATA%\xestrata\data` (the data folder) |
| Math libraries | the 7z's `python\` folder |

**The language:** the window follows Windows' display language (English, German, French, Spanish, Japanese, Korean,
Portuguese, Russian or Chinese). `icarus.exe --lang ja` picks one. Setup's steps and the model descriptions are in
English.

**If the window fails:** it writes why to `%LOCALAPPDATA%\xestrata\state\launcher.log`. If it closes without a word,
start it from a Command Prompt with `icarus.exe --software-render`, which draws it without the GPU.

**Updating:** unpack the new 7z into a folder of its own and start its `icarus.exe`. Settings and models carry over. The
math libraries are not in the new folder, so setup offers them again.
