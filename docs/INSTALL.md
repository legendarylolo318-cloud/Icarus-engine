<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Installing Icarus: the details

The short way is in the [README](../README.md#install). This page has the rest: requirements in full, AMD GPU support,
packages, Podman and Windows.

> [!IMPORTANT]
> Icarus has published no release yet. The releases at MistVVK/XeStrata are XeStrata's: they have no helper PC and none
> of Icarus's changes. Build Icarus's packages from this repository until it has releases of its own.

## What you need

| | |
| --- | --- |
| GPU | Intel Arc (A series, B series), AMD Radeon (RDNA2 or later, [AMD GPUs](#amd-gpus)), or an NVIDIA GPU (Pascal or later; Pascal has no tensor cores and runs the slower paths). 12 GB of VRAM or more is recommended (less works, but slower). |
| CPU | x86-64 with AVX2. With AVX-512 (F, BW, VL, VNNI, VBMI) the CPU's part runs on AVX-512. |
| RAM | Usually 32-62 GB; see [the models in full](MODELS.md). The small Sync-XS needs 24 GiB; the largest sizes 100 GB or more. |
| Disk | About 60-110 GB for the model (up to 190 GB for the largest sizes), and about 5 GB for the MTP layer. An SSD (NVMe) is strongly recommended. |
| OS | Linux (the packages are for Ubuntu 26.04 and Fedora 44 and 45; on other distributions, [Podman](#podman) or [from the source](BUILD.md#installing-from-the-source)), Windows 10 and 11 (x64, [Windows](#windows)). WSL 2 may work. |
| BIOS | For a discrete GPU: Above 4G Decoding and Re-Size BAR on, CSM off. |

- **Matrix engines:** Intel's XMX, AMD's WMMA (RDNA3 or later) and NVIDIA's tensor cores are used; a GPU without
  them computes with integer dot-product instructions such as DP4a. Which one is chosen comes from what the GPU
  reports, and it runs without them too.
- **GPUs checked:** development and checks are done on an Arc Pro B70 (Xe2, 32 GB). On NVIDIA, an RTX 4070 and an
  RTX 3070 are checked; on AMD, an RX 9060 XT (RDNA4). On an Arc A380 only the arithmetic is checked. Windows is
  checked on an RTX 3050 Laptop (4 GB). Smaller cards are checked by limiting the memory and XMX the B70 may use.
- **The GPU's name:** `icarus --check` and Monitor show the card's product name from udev's PCI database (or the
  PCI ID's name when it is not there); the die name alone is not shown.
- **The processor's own graphics:** checked up to starting and prefill. Its memory is shared with the RAM,
  and most have no XMX, so it is slow.


## AMD GPUs

On AMD GPUs, prefill's dense matrix products run in the distribution's ROCm rocBLAS and hipBLASLt.
So Icarus runs only on the GPUs the distribution's rocBLAS has code for.
When AMD's own ROCm is installed (the amdrocm packages, `/opt/rocm/core-<version>`) and holds the three libraries the
engine links and the code of the GPUs in use, setup uses that one instead and does not ask for the distribution's (the
engine's library path is pointed at it).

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

- **On an RX 6700 or an RX 7600, use Fedora 44 or 45.** Ubuntu 26.04's rocBLAS has no code for these GPUs.
- The RX 6600 (gfx1032) and the RX 6500 / 6400 (gfx1034) do not run: neither distribution's rocBLAS has code for them.
- gfx1152 and gfx1153 (some Ryzen AI integrated graphics) do not run: Fedora's rocBLAS (44 and 45) has code for them, but the
  intel/llvm Icarus builds with has no target for them.
- `icarus --check` shows your GPU's gfx after its name.
- The table is that of Ubuntu 26.04's ROCm 7.1 and Fedora 44's 7.1 / 45's 7.2 rocBLAS. Only the RX 9060 XT (gfx1200) has been checked.


## The deb and rpm packages

Build them in a container from this repository ([BUILD](BUILD.md#the-deb-and-rpm-packages)), then install the one for
your GPU with `sudo apt install ./<file>.deb` or `sudo dnf install ./<file>.rpm`. The files still carry XeStrata's name.

| GPU | Ubuntu 26.04 | Fedora 44 / 45 |
| --- | --- | --- |
| Intel, AMD (RDNA2 or later), NVIDIA (Turing or later) | `cuda13.1` | `cuda13.4` (44), `cuda13.5` (45) |
| The same and NVIDIA Pascal or Volta (P100, P40, GTX 10 series, V100) | `cuda12.4` | none ([from the source](BUILD.md#installing-from-the-source)) |
| Intel and AMD with free software only | `free` | `free` |

One package is installed at a time. Run `icarus --setup` afterwards: if a GPU library or the render group is missing, it
prints the command that installs it and stops.

## What setup asks

`icarus --setup` checks the GPU, the RAM and the CPU, then asks. Pressing Enter takes the recommended choice.

- **The model and its size:** see [Choosing a model](../README.md#choosing-a-model).
- **The context:** how much text it can keep in mind at once. It suggests one for your GPU.
- **Images:** whether it should also read pictures.
- **Image models:** which models that make images to install: three models by default (about 60 GB to download together), none for none ([Image generation](IMAGE.md)).
- **Translation model:** auto by default (PLaMo 3 Translate's 2B or 0.8B, by the RAM), no for none ([Translation](TRANSLATE.md)).
- **Experimental speed projection:** an experimental feature that changes how the model answers, off by default.
  Read [what it does](DETAILS.md#experimental-speed-projection-experimental-off-by-default) before you turn it on.

When the driver is old, or something that makes it faster can be installed (oneMKL, cuBLAS, cuDNN), setup says so and shows the command.
Then it downloads the model and starts it, and your browser opens `http://127.0.0.1:8095`.

- **Time:** the first time, the download (60-110 GB) takes a while. If you stop it, the next run continues where it
  stopped. The driver compiles the GPU code the first time it is used, so it ends by running the model once to get
  that done.
- **The PC is slow while the model starts:** it reads 23-50 GB into RAM. The first start takes longest, and the PC
  can respond slowly for 1-3 minutes. Don't close the window; wait.
- **Where things go:** the model files in `~/.local/share/xestrata` (`--data-dir` chooses another place), the settings
  in `~/.config/xestrata`, the logs in `~/.local/state/xestrata`.

**Next time**, run `icarus`: it starts right away. Close its window to stop the model.

**Running it while you are logged in:** `systemctl --user enable --now icarus` keeps the model set up last running
(no browser opens). Set it up with `icarus` once first.
Starting that model again (`icarus`, the window's Start) starts no second server: it connects to the one running.

**The window (optional):** the window that installs, starts and sets up the models is a package of its own,
`icarus-gui` (Ubuntu 26.04 and Fedora 44 and 45; it goes with every variant).
`sudo apt install ./icarus-gui_*.deb` or `sudo dnf install ./icarus-gui-*.rpm` installs it, with the distribution's
.NET 10 runtime.
`icarus gui` or Icarus in the menu opens it.
Without it everything is there through `icarus` in a terminal and the browser; only the window needs .NET.
A distribution without an official .NET 10 package (Debian, for example) has no window: `icarus gui` says so and
stops.

**Updating:** build and install the new package as before. The model's settings are updated at the next start. The
update check is off by default, because it asks for XeStrata's releases.

**Fitting it to your PC:** the engine and setup fit the settings to this PC from what they measure, so usually
nothing is needed. `icarus --calibrate` measures some of the engine's settings on this PC again and keeps the
fastest (about 15-30 minutes, longer on a slow card; it asks first whether to measure anyway).

**Measuring its speed:** `icarus --bench` measures the speed on this PC and where the time goes, and writes a record to the data folder's `records/` (about 40 minutes; stop a running Icarus first).
The record is not sent anywhere. What it measures and what the record holds: [docs/BENCH.md](BENCH.md).

**Changing the package:** on Ubuntu, `sudo apt install` the other one and it replaces the first.
On Fedora, name the installed one and the new one, for example `sudo dnf swap xestrata-contrib-cuda13.4 ./xestrata-free-*.rpm`.

**Removing it:** delete the model files, settings and logs with `icarus --remove-data` (it shows their sizes and asks),
then remove the packages.

```bash
icarus --remove-data
sudo apt purge xestrata-contrib-cuda13.1     # Ubuntu (the package you installed)
sudo dnf remove xestrata-contrib-cuda13.4    # Fedora (the same)
```

Removed without `icarus --remove-data`, the packages leave the model files and settings in your home folder.

Installing from the source with `./setup.sh` is in [docs/BUILD.md](BUILD.md#installing-from-the-source).


## Podman

Only Podman and podman-compose go on the host. Icarus goes into a rootless Fedora 45 container.

> [!IMPORTANT]
> Without an rpm in `container/rpm/`, the image downloads XeStrata's latest release, not Icarus. Build Icarus's Fedora 45
> rpm first ([BUILD](BUILD.md#the-deb-and-rpm-packages)) and put it there. This is not checked under Icarus's name yet.

```bash
cd container                                 # in Icarus's folder, with the rpm in container/rpm/
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose build                         # the image, with the latest release and the GPU libraries
podman compose run --rm icarus --setup     # answer the questions; it downloads the model
podman compose up -d                         # http://127.0.0.1:8095 (podman compose down stops it)
```

- **podman-compose**: `PODMAN_COMPOSE_PROVIDER` makes `podman compose` run podman-compose. Where Docker's compose plugin
  is installed too, it is taken otherwise, and stops unless Podman's API socket runs.
- **GPU**: Intel's as it is. For AMD add `-f compose.yaml -f compose.amd.yaml` after `podman compose`, for NVIDIA
  `-f compose.yaml -f compose.nvidia.yaml` (or `export COMPOSE_FILE=compose.yaml:compose.nvidia.yaml`). With NVIDIA's, an Intel GPU can be used as well.
  NVIDIA needs the NVIDIA Container Toolkit's CDI specification on the host ([docs/BUILD.md](BUILD.md#podman)).
  The container has cuda13.4, so Pascal and Volta (P100, P40, the GTX 10 series, V100) are not used.
- **What the host needs**: the GPU's driver, and your user in the render group (`sudo usermod -aG render $USER`).
- **Where things go**: the settings, logs and model files are the host's own (the same places as the packages below), so the packages and the container can take each other's place and keep them.
- **Other commands**: what follows `icarus`, as in `podman compose run --rm icarus --bench` or `chat`.
- **Updating**: put the new rpm into `container/rpm/`; `podman compose build --pull --no-cache` builds the image again, and `podman compose up -d` restarts it.


## Windows

> [!NOTE]
> The Windows build is not checked under Icarus's name yet, and a helper PC does not work with Windows on either side.
> There is no download: build the 7z with [BUILD](BUILD.md#the-windows-7z).

1. Unpack the `XeStrata-<version>-windows-x64.7z` you built into a folder of your choice.
1. Start `icarus.exe`. It takes you through the install (the GPU and the model, the download) and the start on screen. Setup's questions and options, tuning, measuring the speed and removing the data are on screen too. Installing from your own GGUF files (`--gguf`) is "Install from files on this PC". The window is in Windows' display language (English, German, French, Spanish, Japanese, Korean, Portuguese, Russian or Chinese; English for the others), or the one `icarus.exe --lang ja` names; setup's steps and the models' descriptions are in English. On the console, `icarus-cli.exe` (used as `icarus` on Linux, `icarus-cli chat`, `icarus-cli images` and `icarus-cli gui` included).

- **What it needs:** the [.NET 10 runtime](https://dotnet.microsoft.com/download/dotnet/10.0), the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and the GPU's driver.
  Without the Visual C++ Redistributable, `icarus.exe` says so and stops.
- **GPUs:** Intel, NVIDIA (from Pascal on, the code of the cuda12.4 package) and AMD (RDNA2 and later, the gfx of the "Fedora 44 / 45 and Windows" column [above](#amd-gpus)). AMD needs Adrenalin 26.5.1 or a later driver (`amdhip64_7.dll`).
- **Math libraries:** Intel's oneMKL, NVIDIA's cuBLAS and cuDNN, and AMD's rocBLAS and hipBLASLt are not in the 7z.
  Where they are missing, setup asks whether to install them and, on a y, installs them into the 7z's Python with `pip install`. With `--check`, and where the 7z's folder cannot be written, it only shows the command. Without them Icarus's own kernels do the work.
- **Where things go:** the only things written into the 7z's folder are the math libraries above (in the 7z's `python\`). The settings go to `%APPDATA%\xestrata`, the logs and the rest to `%LOCALAPPDATA%\xestrata`, the models to the data folder (by default `%LOCALAPPDATA%\xestrata\data`). When the window stops on an unexpected error, it leaves why in `%LOCALAPPDATA%\xestrata\state\launcher.log`. When the window closes and leaves nothing there, start it from a Command Prompt with `icarus.exe --software-render`: it is then drawn without the GPU.
- **Updates:** unpack the new 7z into a folder of its own and start its `icarus.exe`. The settings and the models carry over. The math libraries are not in the new 7z's Python, so setup asks again whether to install them.
