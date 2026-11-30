# XeStrata build notes (desktop: RX 9070 XT, gfx1201)

Built 2026-11-30, commit as cloned from `MistVVK/XeStrata` (`xe0.2.20-1`, upstream Strata 0.2.20). No model weights downloaded,
no inference run, no upstream source modified.

## Machine and mode

Intel Core Ultra 7 270K Plus (24 threads), 30 GiB RAM, AMD RX 9070 XT 16 GB (gfx1201) + Arrow Lake iGPU, Arch (zen kernel).
Mode: **free** (`STRATA_LICENSE=free`) with intel/llvm DPC++ 7.2.1 built from source with the HIP target; AMD dense products go
through oneMath's rocBLAS backend + hipBLASLt. Free and contrib-llvm are identical for AMD (BUILD.md). The iGPU needs no extra
build step (the same binary also drives it via Level Zero if `intel-compute-runtime` is installed; it is not).

ROCm on this box is 10.2 (Arch): `rocm-hip-sdk 10.2`, `rocblas 10.2`, `hipblaslt 10.2`, `rocm-llvm 10.2`, `hip-runtime-amd 10.1`.
**gfx1201 is supported**: `rocminfo` lists it and rocBLAS/hipBLASLt ship gfx1201 code. `xestrata-device` reports
`AMD Radeon RX 9070 XT (HIP 71600.0), 32 CUs, 15.9 GiB VRAM`.

## Dependencies

- pacman: **nothing installed by me**. Everything in BUILD.md's Arch row was already present
  (`python base-devel git cmake ninja lld hwloc zstd opencl-headers hip-runtime-amd rocm-device-libs rocm-llvm rocblas hipblaslt hipblas-common`).
- Missing, not installed (no sudo in the session): `blosc2` (optional, compressing saved chats) and `intel-compute-runtime`
  (only for the iGPU). `./setup.sh --check` stops on these; the build itself does not need them. `sudo pacman -S --needed blosc2 intel-compute-runtime`.
- yay/AUR: none. pip/venv: none (no `chat.py` use needed for a build-only task).
- From source: intel/llvm v7.2.1 (`tools/intel_llvm_build.py --yes --keep-build`, into `.tools/intel-llvm/install`; downloads
  ~1 GB and compiles ~4,750 objects; includes ROCm device libs built on its own LLVM, `install/amdgcn/bitcode`).
  oneMath (XeStrata fork, tag `xestrata-13`) and other deps are fetched by CMake itself.
- llama.cpp pinned `3cf03257f219afbe7334045ff7c6a06ac68c627d`: fetched with setup.py's own `get_llama_cpp()` (zip + tree SHA-256
  check) into `third_party/main/llama.cpp`.

## CMake flags and commands

```bash
cd ~/projects/XeStrata
python3 tools/intel_llvm_build.py --yes --keep-build          # once; resumable
python3 -c "import setup; setup.get_llama_cpp()"              # once; verified fetch
L=$PWD/.tools/intel-llvm/install
cmake -S . -B build/free -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$L/bin/clang++ -DCMAKE_C_COMPILER=$L/bin/clang \
  -DSTRATA_LICENSE=free -DSTRATA_ENABLE_XE=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GGML_DIR=$PWD/third_party/main/llama.cpp -DSTRATA_HIP_ARCHS=gfx1201 -DSTRATA_BUILD_TESTS=ON
cmake --build build/free -j3                                  # 732 steps
export LD_LIBRARY_PATH=$L/lib:/opt/rocm/lib                   # to run (free build: no oneAPI env)
cd build/free && ctest -j8 -LE slow --output-on-failure
```

Jobs: BUILD.md says about one job per 12 GB RAM (one SYCL TU needs several GB; 16 jobs OOM'd on a 92 GB box), so I used `-j3`
on 30 GiB instead of `-j$(nproc)` (24). Deliberate deviation. The full build took roughly 40 minutes.

## Results

- Engine: `build/free/xestrata-engine` (`--help` prints, exit 0, no model); also `xestrata-device`, `xestrata-load`, `xestrata-plan`, `xestrata-vision`.
  The `/health` HTTP server is the Python `serve/`, launched by `./setup.sh`; not exercised.
- `ctest -j8 -LE slow`: **188/188 passed** in 41 s (GPU tests ran on the 9070 XT). 9 skipped: `platform_memory_test` and
  `io_priority_test` (memlock `ulimit -l` is 8 MiB; raise it, see below), `remote_experts_test`, `expert_multi_test` (AVX-512,
  this CPU has none, or needs a second GPU), numpy-based parity tests (no numpy), `seedvr2_convrot_parity`, `gdn_chunk_parity`,
  `qsa_selection_896_fixture`. The `slow` label was not run. AVX-512 paths were not exercised (AGENTS.md wants SDE for that): `unverified`.
- `build/free/BUILD.json` still says "no inference executable" in its scope string; the engine did build.

## Errors hit and fixes

1. First `cmake` configure: `third_party/main/llama.cpp/ggml` missing. setup.py normally fetches it; ran its fetch function. Fixed.
2. The machine rebooted/shut down mid-session (`claude-idle-off` watchdog: 45 min without input or Claude file activity powers off).
   The intel/llvm install had already finished, so only the XeStrata build was affected. Mitigation used for the run:
   `touch /run/user/1000/stay-on` plus `systemd-inhibit`; both removed afterwards. Make sure to use `stay-on` for long builds.
3. No build errors otherwise (7 compiler warning lines, not investigated).

## Memory requirements vs this machine

Model: Qwen3.8-Flash-Next, 24,576 experts (48 x 512), Q2_0 blob 1.38 MB each = ~34 GB of experts; 60-110 GB on disk with the n-gram table
(28.8 GB, read from SSD) and MTP (~6 GB). The GPU keeps dense weights, KV and a hot-expert cache in VRAM; RAM keeps the rest.
Setup wants experts + ~10 GB headroom in RAM, else it picks **low-RAM mode** (`--low-ram auto`: experts read from the GGUF/`experts.bin`
files, slower; DETAILS.md "Less RAM than the model").

- Desktop (30 GiB RAM, 15.9 GiB VRAM): the 34 GB Q2_0 experts do not fit RAM + headroom, so expect low-RAM/mmap mode for the
  largest packs; smaller IQ quants (IQ2_XS, IQ3_XXS) fit better. DETAILS.md measured decode on an RX 9060 XT / 32 GB (IQ3_XXS) at
  11.6 -> 26 tok/s at 1K from files. Needs `ulimit -l` >= the pinned copy (currently 8 MiB: raise `memlock` in `/etc/security/limits.conf`).
- Laptop (16 GB RAM, 8 GB VRAM, NVIDIA): not built here. Experts cannot be RAM-resident at all, so it is **file-backed mode only**:
  speed set by NVMe random reads; upstream numbers for an RTX 4070 12 GB with 32 GB RAM in low-RAM mode were 13-35 tok/s (IQ3_XXS),
  so 8 GB VRAM / 16 GB RAM will be lower. Usable in principle with a small quant (`./setup.sh --check` prints the per-size
  estimate); `unverified` until run. Needs contrib-llvm (CUDA toolkit + `nvidia` driver, `STRATA_CUDA_ARCHS` for the dGPU; check
  that it selects the dGPU not the iGPU) and no oneMKL on the laptop (no Intel dGPU).
