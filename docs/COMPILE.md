<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Compile Icarus from Source

Step-by-step build guide for your **main PC** and an optional **helper PC**. Setup handles the compiling for you — for manual CMake builds and packaging, see [BUILD.md](BUILD.md).

> **Jump to:** [Before You Start](#before-you-start) · [Main PC](#the-main-pc) · [Helper PC](#a-helper-pc) · [Common Build Issues](#when-something-goes-wrong)

---

## Before you start

You need on each PC:
- **Linux:** Ubuntu 26.04, Fedora 44/45, Arch, or newer.
- **GPU:** AMD (RX 6000+), Intel Arc, or NVIDIA.
- **Disk:** ~30 GB for the build (plus 20–110 GB for models on the main PC).
- **Time:** 20–40 minutes for the first build (+15 min if setup needs to build its compiler first; it asks before doing so).
- **Git:** `sudo apt install git`, `sudo dnf install git`, or `sudo pacman -S git`.

| GPU | Build Mode | Notes |
| --- | --- | --- |
| **AMD or Intel** | `free` or `contrib-llvm` | Pass `--license free` for free-software-only builds |
| **NVIDIA** | `contrib-llvm` | Requires NVIDIA driver + CUDA toolkit |

---

## The main PC

### 1. Clone the repository
```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
```

### 2. Run setup
```bash
./setup.sh
```
- Press **Enter** to accept the recommended model.
- Setup lists missing build packages and asks your password to install them.
- It then compiles the engine, downloads the model, and starts the server. *(Safe to re-run if interrupted — it resumes where it left off.)*

### 3. Use it
Your browser opens <http://127.0.0.1:8095>, and `icarus` works from any terminal:

| Task | Command |
| --- | --- |
| Start Icarus | `icarus` |
| Terminal chat | `icarus chat` |
| Swarm mode ([SWARM.md](SWARM.md)) | `icarus chat --swarm 2 "a task"` |
| Monitor PC &amp; helper load | `icarus monitor` |
| Add a model / change settings | `icarus change` |
| List commands | `icarus help` |
| Update after `git pull` | `./update.sh` |

> [!TIP]
> If `icarus` isn't found, `~/.local/bin` isn't on your `PATH`. Run `./setup.sh` from the repo folder instead (e.g., `./setup.sh change`).

---

## A helper PC

The helper PC needs **no model files** — it just runs a lightweight worker that lends its RAM and GPU over Ethernet.

### 1. Clone the repository
```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
```

### 2. Build, start, and get a pairing code
```bash
./setup.sh helper
```
First run installs build dependencies and compiles the engine (20–40 min). It then starts a background service, prints the helper's IP address, and displays a one-time pairing code.

### 3. Open the firewall
If a firewall is active, run the port `5555` command printed in step 2.

### 4. Connect from the main PC
```bash
icarus connect                    # auto-discover on LAN
# or specify the IP directly:
icarus connect 192.168.1.20
```
Enter the pairing code when prompted. Setup counts both PCs' memory, recommends a model that fits, and tells you if swapping roles (main vs. helper) would be faster.

### Helper management commands

| Task | Command |
| --- | --- |
| Check service status | `icarus helper status` |
| Show a new pairing code | `icarus helper pair` |
| Update after `git pull` | `./update.sh` *(rebuilds &amp; restarts automatically)* |
| Stop &amp; disable helper | `icarus helper off` |

For full networking and tuning details, see [NET_EXPERTS.md](NET_EXPERTS.md).

---

## When something goes wrong

- **"No access to the GPU":** Add your user to the `render` group, then log out and back in:
  ```bash
  sudo usermod -aG render $USER
  ```
- **Missing package:** Run `./setup.sh --packages` to print the install command.
- **Build killed (OOM):** Compiling uses several GB of RAM per thread. Close other programs and re-run `./setup.sh`.
- **Main PC can't find helper:** Verify `icarus helper status` shows it running, port `5555` is open, and pass the IP address explicitly (`icarus connect 192.168.1.20`).

---

## Building by hand

For development without `setup.sh`: build the compiler with `tools/intel_llvm_build.py`, then configure and build with CMake. See [BUILD.md](BUILD.md#the-engine) for flags and tests.
