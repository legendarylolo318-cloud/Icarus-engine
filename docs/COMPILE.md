<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Compile Icarus from Source

Step-by-step build guide for your **main PC** and an optional **helper PC**. Setup handles the compiling for you — for manual CMake builds and packaging, see [BUILD.md](BUILD.md).

> **Jump to:** [Before You Start](#before-you-start) · [Build Dependencies](#build-dependencies) · [Building](#building) · [Troubleshooting](#troubleshooting)

---

## Before you start

You need on each PC:
- **Linux:** Ubuntu 26.04, Fedora 44/45, Arch, or newer.
- **GPU:** AMD (RX 6000+), Intel Arc, or NVIDIA.
- **Disk:** ~30 GB for the build (plus 20–110 GB for models on the main PC).
- **Time:** 20–40 minutes for the first build (+15 min if setup needs to build its compiler first; it asks before doing so).

| GPU | Build Mode | Notes |
| --- | --- | --- |
| **AMD or Intel** | `free` or `contrib` | Pass `--license free` for free-software-only builds |
| **NVIDIA** | `contrib` | Requires NVIDIA driver + CUDA toolkit |

---
## Build Dependencies
### Core Dependencies
| Distribution | Install command |
| --- | --- |
| Fedora | `sudo dnf install python3 git cmake ninja-build gcc-c++ lld hwloc-devel libzstd-devel libzstd-static openssl-devel opencl-headers blosc2-devel`
| Ubuntu (26.04) | `sudo apt install python3-venv git cmake ninja-build build-essential lld libhwloc-dev libzstd-dev libssl-dev opencl-headers libblosc2-dev`
| Arch | `sudo pacman -S python git cmake ninja base-devel lld hwloc zstd openssl opencl-headers blosc2`

### AMD GPUs
| Distribution | Install command |
| --- | --- |
| Fedora | `sudo dnf install rocm-hip-devel rocm-device-libs rocm-clang rocm-clang-runtime-devel rocblas-devel hipblaslt-devel hipblas-common-devel`
| Ubuntu (26.04) | `sudo apt install libamdhip64-dev rocm-device-libs-21 clang-21 libclang-rt-21-dev librocblas-dev libhipblaslt-dev libhipblas-common-dev`
| Arch | `sudo pacman -S hip-runtime-amd rocm-device-libs rocm-llvm rocblas hipblaslt hipblas-common`

### Nvidia GPUs
| Distribution | Install command |
| --- | --- |
| Fedora 45 | `sudo dnf install cuda-toolkit-13-5`
| Fedora 44 | `sudo dnf install cuda-toolkit-13-4`
| Ubuntu (26.04) | `sudo apt install nvidia-cuda-toolkit`
| Arch | `sudo pacman -S cuda`

Specific CUDA toolkits (manual): [NVIDIA CUDA downloads](https://developer.nvidia.com/cuda-downloads)

### Intel GPUs
| Distribution | Install command |
| --- | --- |
| Fedora | `sudo dnf install oneapi-level-zero oneapi-level-zero-devel intel-level-zero`
| Ubuntu (26.04) | `sudo apt install libze1 libze-intel-gpu1 libigc2 libigdfcl2`
| Arch | `sudo pacman -S level-zero-loader intel-compute-runtime` |

With an Intel GPU and the `contrib` build mode, also install oneMKL 2026.2 (`intel-oneapi-mkl-sycl-devel-2026.2` on Fedora and Ubuntu; Arch has no oneMKL package — use the Intel offline installer). The `free` mode does not need it.

## Building
First clone the repository
```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
```
### Automatic Build/Compilation
Run the setup script (alternatively with `.venv/bin/python setup.py`, after a first `./setup.sh` run has created `.venv`)
```bash
./setup.sh
```
- On a local network, run `./setup.sh share` if accessing externally within that network (shorthand for `--host 0.0.0.0 --api-key auto`)
- On first launch a setup wizard will have the option to build the engine
- Alternatively the engine can be compiled in the UI in the "Models" tab if the UI detects no model has been built

### Manual Build/Compilation
Setup venv and install python deps
``` bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
Build the compiler (skip if dpclang++ >= 7 is installed and you use free mode). Run one of these, not both — the free build has no CUDA target, so NVIDIA needs the `--contrib` one:
``` bash
.venv/bin/python tools/intel_llvm_build.py --yes            # free
.venv/bin/python tools/intel_llvm_build.py --contrib --yes  # NVIDIA / contrib
```
Fetch pinned llama.cpp (or omit -DSTRATA_GGML_DIR and let CMake FetchContent do it)
``` bash
mkdir -p third_party/main
curl -L -o third_party/main/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d.zip \
  https://github.com/ggml-org/llama.cpp/archive/3cf03257f219afbe7334045ff7c6a06ac68c627d.zip
unzip -q -o third_party/main/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d.zip -d third_party/main/_unpack
mv third_party/main/_unpack/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d \
   third_party/main/llama.cpp
rm third_party/main/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d.zip
rm -rf third_party/main/_unpack
```
#### Free (Intel / AMD) — set HIP_ARCHS for AMD, leave empty for Intel-only
`gfx1200` below is an AMD placeholder — change it to your card's architecture, or leave `-DSTRATA_HIP_ARCHS=` empty for Intel-only. `STRATA_HIP_ARCHS` only controls AMD code; Intel code is always built through the XE/SYCL path.
``` bash
export LD_LIBRARY_PATH=$PWD/.tools/intel-llvm/install/lib:$LD_LIBRARY_PATH
cmake -G Ninja -DCMAKE_MAKE_PROGRAM="$(command -v ninja)" -S . -B build-xe \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$PWD/.tools/intel-llvm/install/bin/clang++ \
  -DCMAKE_C_COMPILER=$PWD/.tools/intel-llvm/install/bin/clang \
  -DSTRATA_LICENSE=free \
  -DSTRATA_CUDA_ARCHS= \
  -DSTRATA_HIP_ARCHS=gfx1200 \
  -DSTRATA_ONEMKL=OFF \
  -DSTRATA_ENABLE_XE=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DSTRATA_CPU_BASELINE=avx2 \
  -DSTRATA_GGML_DIR=$PWD/third_party/main/llama.cpp
```
#### Contrib (NVIDIA; add oneMKL only with an Intel GPU + oneMKL 2026.2)
This example is NVIDIA-only: `-DSTRATA_HIP_ARCHS=` stays empty and `-DSTRATA_ONEMKL=OFF`. With an AMD GPU, set `-DSTRATA_HIP_ARCHS=gfx1200` to your card's architecture (`STRATA_HIP_ARCHS` only controls AMD code). With an Intel GPU and oneMKL 2026.2 installed, replace `-DSTRATA_ONEMKL=OFF` with `-DSTRATA_ONEMKL=ON -DMKL_ROOT=/opt/intel/oneapi/mkl/2026.2`.
``` bash
export LD_LIBRARY_PATH=$PWD/.tools/intel-llvm-contrib/install/lib:$LD_LIBRARY_PATH
cmake -G Ninja -DCMAKE_MAKE_PROGRAM="$(command -v ninja)" -S . -B build-xe \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$PWD/.tools/intel-llvm-contrib/install/bin/clang++ \
  -DCMAKE_C_COMPILER=$PWD/.tools/intel-llvm-contrib/install/bin/clang \
  -DSTRATA_LICENSE=contrib \
  -DSTRATA_CUDA_ARCHS=auto \
  -DSTRATA_HIP_ARCHS= \
  -DSTRATA_ONEMKL=OFF \
  -DSTRATA_ENABLE_XE=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DSTRATA_CPU_BASELINE=avx2 \
  -DSTRATA_GGML_DIR=$PWD/third_party/main/llama.cpp
```
Build all parts (jobs = max(2, min(cores/2, RAM_GiB/12)))
``` bash
cmake --build build-xe \
  --target strata strata-device strata-image strata-vision icarus-net-worker -j 4  # replace 4 with your job count
```

Install into engine/ (setup also writes engine/BUILD.json; raw build does not)
``` bash
mkdir -p engine
cp build-xe/strata            engine/icarus-engine
cp build-xe/strata-device     engine/icarus-device
cp build-xe/strata-image      engine/icarus-image
cp build-xe/strata-vision     engine/icarus-vision
cp build-xe/icarus-net-worker engine/icarus-net-worker
```

For a more in-depth explanation of the build as well as additional flags refer to [Building Icarus](BUILD.md)

## Troubleshooting

- **"No access to the GPU":** Add your user to the `render` group, then log out and back in:
  ```bash
  sudo usermod -aG render $USER
  ```
- **Missing package:** Run `./setup.sh --packages` to print the install command.
- **Build killed (OOM):** Compiling uses several GB of RAM per thread. Close other programs and re-run `./setup.sh`.
- **Main PC can't find helper:** Verify `icarus helper status` shows it running, port `5555` is open, and pass the IP address explicitly (`icarus connect 192.168.1.20`).

---
