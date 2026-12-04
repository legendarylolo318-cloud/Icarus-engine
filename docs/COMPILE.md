<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Compile Icarus yourself

This guide builds Icarus from the source, step by step: first the **main PC** (the one that runs the model), then a
**helper PC** (a second PC that lends its memory and GPU). You only need the helper part if you have a second PC.

Setup does the compiling for you. You run one command, it checks your PC, tells you what is missing, and builds.
[BUILD.md](BUILD.md) has every detail, for when you want to know more or build by hand.

## Before you start

You need, on each PC:

- **Linux**: a current distribution (Ubuntu 26.04, Fedora 44 or 45, Arch, or newer).
- **A GPU**: AMD (RX 6000 series or newer), Intel Arc, or NVIDIA.
- **Time**: the first build takes 20 to 40 minutes. If setup has to build its compiler first, add about 15 minutes.
  It asks before it does.
- **Disk**: about 30 GB for the build. The main PC also needs room for the model (20 to 110 GB, setup tells you).
- **git**: `sudo apt install git`, `sudo dnf install git` or `sudo pacman -S git`.

Which build you get depends on the GPU, and setup picks it:

| GPU | Build | Notes |
| --- | --- | --- |
| AMD or Intel | free or contrib-llvm | Add `--license free` to build with free software only |
| NVIDIA | contrib-llvm | Needs NVIDIA's driver and the CUDA toolkit |

## The main PC

**1. Get the source.**

```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
```

**2. Run setup.**

```bash
./setup.sh
```

It asks which model you want (Enter takes the recommended one). Before compiling, it shows the packages the build needs
and offers to install them (your password is asked). Then it compiles the engine, downloads the model and starts it. If
it stops partway, run it again: it continues where it stopped.

**3. Use it.** Your browser opens <http://127.0.0.1:8095>. From then on the `icarus` command works from any folder:

| To | Run |
| --- | --- |
| Start the model | `icarus` |
| Chat in the terminal | `icarus chat` |
| Several agents of the model at once ([SWARM](SWARM.md)) | `icarus chat --swarm 2 "a task"` |
| Watch the load (this PC and the helper) | `icarus monitor` |
| Add a model or change settings | `icarus change` |
| See the commands | `icarus help` |
| Update after a `git pull` | `./update.sh` |

If `icarus` is not found, `~/.local/bin` is not on your PATH: use `./setup.sh` in the folder instead (`./setup.sh
change`, and so on).

## A helper PC

The helper needs **no model**. It only runs a small worker, and the main PC sends it the parts of the model it should hold.

**1. Get the source**, as on the main PC:

```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
```

**2. Build and start the helper, and show a pairing code.**

```bash
./setup.sh helper
```

The first time, this offers the build's packages and compiles the engine (20 to 40 minutes). Then it starts the helper as
a service that comes back by itself when you log in, prints the helper's address and shows a one-time pairing code.
Later, `icarus helper` shows a new code.

**3. Open the firewall.** If a firewall is running, step 2 printed the command that opens port 5555. Run it.

**4. On the main PC**, connect to the helper and type the code:

```bash
icarus connect
```

It looks for the helper on your network. You can give its address instead (`icarus connect 192.168.1.20`).
Setup then counts both PCs' memory and recommends a model that fits. It also says if the helper would make the better main
PC.

**On the helper later:**

| To | Run |
| --- | --- |
| See whether it runs | `icarus helper status` |
| A new pairing code | `icarus helper pair` |
| Update after a `git pull` | `./update.sh` (it rebuilds and restarts the helper) |
| Stop it for good | `icarus helper off` |

More about helpers: [NET_EXPERTS.md](NET_EXPERTS.md).

## When something goes wrong

- **"no access to the GPU"**: add yourself to the render group, then log out and back in.

  ```bash
  sudo usermod -aG render $USER
  ```

- **A package is missing**: `./setup.sh --packages` prints the command that installs them; run it.
- **The build was killed**: compiling takes several GB of RAM per job. Close other programs and run setup again.
- **The main PC does not find the helper**: check that `icarus helper status` says it runs, and that port 5555 is
  open on the helper. Give the address instead of `find`.

## Building by hand

For development, without setup: build the compiler with `tools/intel_llvm_build.py`, then the engine with CMake.
[BUILD.md](BUILD.md#the-engine) has the commands, the build options and the tests.
