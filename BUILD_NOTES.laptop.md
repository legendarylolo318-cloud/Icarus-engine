# XeStrata build notes: the laptop (2026-11-30)

Build only. No model weights downloaded, no inference run, no upstream source changed (`git status` is clean; `LOCAL.md`, `.tools/`, `build/` and `third_party/main/llama.cpp` are git-ignored).

Items marked **unverified** were not checked on this machine.

## Machine

| | |
| --- | --- |
| OS | Arch Linux, Hyprland, kernel 7.3.6-zen1 |
| CPU | i7-13620H, 16 threads, AVX2, no AVX-512 |
| RAM | 16 GB DDR5 (15 GiB shown), swap 47 GB (zram 15 GB plus a disk swap) |
| dGPU | NVIDIA GeForce RTX 4060 Laptop (AD107M), 8188 MiB, compute capability 8.9 (`sm_89`), PCI 0000:01:00.0 |
| iGPU | Intel UHD Graphics (Raptor Lake-P), PCI 0000:00:02.0, no VRAM of its own |
| Driver | nvidia-open-dkms 620.73.04, CUDA 13.5 (needs 12.0 or newer: yes) |
| Toolkit | `cuda` 13.5.0-1 in `/opt/cuda`, with cuBLAS; no cuDNN |

## Build result

- Build mode: contrib-llvm (`-DSTRATA_LICENSE=contrib`), Release, Ninja. Compiler: intel/llvm v7.2.1 (DPC++, clang 23.1.1) with the CUDA target, commit `ea269d5f7189`.
- Build status: 727 of 727 steps, 0 failures, 0 compiler warnings counted in the log.
- Tests: `ctest -j2 -LE slow` gave 188 of 188 passed (12 of them skipped, reasons below), 131 s.
- Binaries (in `build/contrib-llvm/`):
  - `xestrata-engine` (195 MB)
  - `xestrata-device` (5.3 MB)
  - the test executables
- Device check: `xestrata-device --list-devices` lists both GPUs. Ordinal 0 is the RTX 4060 (CUDA, 8 GB, free 7.57 GiB), ordinal 1 is the UHD iGPU (Level Zero, integrated).
- Device picked by default: ordinal 0, the RTX 4060. `xestrata-device` printed `device 0: NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 13.5)`, 24 compute units, subgroup size 32, FP64 yes. The code sorts integrated GPUs after discrete ones (`src/core/device.cpp`).
- `xestrata-engine --help` prints its usage without loading a model.
- Disk: `build/contrib-llvm` 16 GB, `.tools` 7.8 GB.

### Skipped tests (all expected; none is a failure)

| Test | Reason |
| --- | --- |
| `io_priority_test` | Windows only |
| `platform_memory_test` | `ulimit -l` is 8192 KiB, below the 256 MiB it locks (BUILD.md notes this) |
| `remote_experts_test` | needs a second GPU as helper |
| `gdn_chunk_parity` | opt-in (`XESTRATA_GDN_CHUNKED=1`) |
| `mf_block_parity`, `_rows`, `_rows_mlp` | no `torch` in the interpreter |
| `qsa_selection_896_fixture` | `XESTRATA_QSA_896_FIXTURES` unset |
| `expert_multi_test` | CPU lacks AVX-512 (it would need Intel SDE) |
| `bf16_gemm_parity_numpy`, `cpu_i8_gemm_parity_numpy` | no `shapes.txt` fixture |
| `seedvr2_convrot_parity` | skipped; reason not printed (**unverified**) |

The 188 tests are the ones that need no model weights. The slow-labelled tests (3 more of the 191) were not run. The GPU tests ran on the RTX 4060 only; none was run on the iGPU (**unverified**).

## Dependencies

| Item | How | Notes |
| --- | --- | --- |
| `ninja` | pacman (you ran it) | was the only missing package of the common set |
| `level-zero-loader`, `intel-compute-runtime` | pacman (you ran it) | `setup.sh --check` refuses to continue without them; they also make the iGPU a SYCL device |
| already present | pacman | `cuda`, `cmake`, `lld`, `hwloc`, `zstd`, `opencl-headers`, `blosc2`, `base-devel`, `git`, `python`, nvidia driver |
| intel/llvm v7.2.1 with CUDA | built from source by `tools/intel_llvm_build.py` | into `.tools/intel-llvm-contrib/install` |
| llama.cpp (pinned `3cf03257`) | `setup.get_llama_cpp()` (downloads, hash-verified) | into `third_party/main/llama.cpp` |
| oneMath (XeStrata's fork, tag `xestrata-13`) | fetched by CMake at configure | cuBLAS backend built |
| oneDNN | fetched by CMake | stamp step in the build |
| not installed | | oneMKL (not in Arch repos; `STRATA_ONEMKL=OFF`), cuDNN, ROCm, ccache, yay (not needed) |

No system pip was used.

## CMake flags

```bash
cd ~/projects/XeStrata
C=$PWD/.tools/intel-llvm-contrib/install
cmake -S . -B build/contrib-llvm -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$C/bin/clang++ -DCMAKE_C_COMPILER=$C/bin/clang \
  -DSTRATA_LICENSE=contrib -DSTRATA_ENABLE_XE=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GGML_DIR=$PWD/third_party/main/llama.cpp -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_CUDA_ARCHS=sm_89 -DSTRATA_ONEMKL=OFF
```

- `STRATA_CUDA_ARCHS=sm_89` comes from nvidia-smi's compute capability 8.9. CMake confirmed `contrib: NVIDIA architectures 'sm_89', oneMKL backend OFF` and `CUDA toolkit /opt/cuda: CUDA 13.5: code for sm_89, cuBLAS`. The code is built for the NVIDIA dGPU only.
- `STRATA_ONEMKL=OFF` is explicit. Its default (`auto`) would switch on oneMKL because the machine has an Intel iGPU, and oneMKL is not available on Arch. This is a deviation from the repo's default, as you asked.
- Not set, so default: `STRATA_PORTABLE=ON`, `STRATA_CUDA_PATH=auto` (took `/opt/cuda`), `STRATA_CUDA_PTX=auto`.
- cuDNN headers were not found, so image attention on NVIDIA takes XeStrata's own kernel.

## Rebuild

Long jobs run in the background, with sleep blocked (`systemd-inhibit --what=sleep:idle`).

```bash
cd ~/projects/XeStrata
systemd-inhibit --what=sleep:idle --who=xestrata --why=build cmake --build build/contrib-llvm -j2
```

Run and test with the toolchain's libraries on the path (without it every test that links `libsycl.so.9` fails to start):

```bash
export LD_LIBRARY_PATH=$HOME/projects/XeStrata/.tools/intel-llvm-contrib/install/lib
build/contrib-llvm/xestrata-device --list-devices
build/contrib-llvm/xestrata-engine --help
(cd build/contrib-llvm && ctest -j2 -LE slow --output-on-failure)
```

Rebuild the toolchain (resumable, uses the kept build tree):

```bash
python3 tools/intel_llvm_build.py --contrib --yes --keep-build --jobs 8
```

The toolchain script says it is finished and reuses the install when run again; `--rebuild` forces a rebuild.

## Jobs deviation from the repo's rule

BUILD.md says to use about one compile job per 12 GB of RAM. For 16 GB that means 1, at most 2.

- **XeStrata (SYCL files):** built with `-j2`, as asked. Load average reached about 18, because each SYCL file compiles its host and device parts as parallel subprocesses. RAM peaked at about 7 GiB used of 15 and never went close to the limit.
- **intel/llvm toolchain:** started at `--jobs 2`, then restarted (resumable) at `--jobs 6` and `--jobs 8` on your OK. This deviates from the -j1/-j2 instruction. Reason: plain LLVM compilation uses about 1 GiB per job here (RAM stayed at 4–7 GiB used). Speed went from about 450–600 steps per 10 minutes at `-j2` to about 135 steps a minute at `-j8`.
- Total wall time (from the log timestamps): toolchain about 65 min including the restarts (about 14:56 to 16:01), XeStrata about 28 min (16:02 to 16:29), the 188 tests 131 s.

## Errors hit and fixes

1. **`ninja` missing.** Fix: you ran `sudo pacman -S --needed ninja`.
2. **`./setup.sh --check` stopped on missing packages** (`level-zero-loader`, `intel-compute-runtime`), even though only the NVIDIA build was wanted. Fix: you installed them; `--check` then ran to the end. They were not needed for the CUDA build itself.
3. **First ctest run: about 100 failures in 0.00 s**, `libsycl.so.9: cannot open shared object file`. My mistake: I started `ctest` without `LD_LIBRARY_PATH`. That run was discarded (`~/.cache/xestrata-build/ctest-run1-invalid-no-ldpath.log`). The rerun with the library path passed everything.
4. `intel_llvm_build.py` stopped with SIGINT twice, on purpose, to change `--jobs`. It resumed without losing work.
5. No compile or link errors in the toolchain or in XeStrata. During the toolchain build, `xmx_probe` printed `no GPU reports FP16 and BF16 matrix engines to this build`; this probe is about Intel XMX and is not an error. The NVIDIA tensor cores are used through `mma_gemm`, which reads its tile shape from the device (AGENTS.md); whether it is chosen on the 4060 was not measured (**unverified**).

## RAM and VRAM: what the models need against this laptop

`./setup.sh --check` (no downloads; full output in `~/.cache/xestrata-build/setup-check.txt`) says:

- GPU 1: RTX 4060, 8 GB, "can be used". Its warning: less than 12 GB of VRAM, most experts stay on the CPU and it will be slow.
- RAM 15 GB: "less than the 26.0 GB the smallest Qwen3.8-Flash-Next model needs; the smaller models run on the GPU".
- CPU: AVX2 only.
- Qwen3.8-Flash-Next: every size is marked "does not fit".
  - IQ1_M needs about 32 GB RAM, and Q2_0, IQ2_XS and most UD sizes about 48 GB.
  - IQ3_XXS about 60 GB, Q8_0 about 136 GB.
  - Smaller entries: Sync-XS about 24 GB, Gyro-Coder about 26 GB, Gyro-S about 36 GB.
- Mid-size models (Ornith-1.5-35B-A3B, Qwen3.6-35B-A3B, llm-jp, Inkling-2-Mini) need about 18–46 GB of RAM and VRAM together; `--check` says "slow (the experts that do not fit are read from the SSD)".
- Small dense models fit: Qwen3.5-9B Q4_K_M (about 8 GB VRAM at 32K), Qwen3.5-2B and 0.8B (3–6 GB at 128K). Qwen3.5-9B Q6_K and larger do not fit.

### Is low-RAM / disk-expert mode usable?

- **What it is** (DETAILS.md, "Less RAM than the model"): when the experts do not fit RAM (with about 10 GB left for the rest), the engine reads them from the GGUF files on the SSD instead of holding them in RAM. The GPU keeps a cache of the hottest ones. The docs say this is slower, and the slowdown grows with the fraction not cached.
- **Mechanically possible here:** setup's `--low-ram auto` would choose it, and `--check` classes the mid-size models as "slow" and not "does not fit". The Qwen3.8 sizes are reported as "does not fit" at 15 GB of RAM, so I would not expect setup to offer them without an override; I did not test an override (**unverified**).
- **Practically:** with 8 GB VRAM (about 7.5 GiB free) and about 11 GiB of RAM free in normal desktop use, the expert cache would hold a small share of a 24–60 GB model, so most expert reads would come from the SSD. The docs' own numbers for low-RAM mode come from 31–32 GB machines (RX 9060 XT 32 GiB: 11.6 to 26 tok/s; RTX 4070: 13 to 35 tok/s at 1K). There is no measurement for 16 GB RAM or this laptop, so usable speed is **unverified**; expect it to be well below those.
- **Other constraints:**
  - `ulimit -l` is 8192 KiB, but the engine `mlock`s the experts it keeps in RAM. DETAILS.md says to raise `memlock` (limits.conf or `DefaultLimitMEMLOCK`) and log in again, or an unlocked copy gets swapped.
  - The laptop has 47 GB of swap, but the docs report that swapping out an unlocked expert copy halved decode speed.
  - The first-start `experts.bin` file on the Q2_0 AVX-512 path (about 40 GB) does not apply to this AVX2-only CPU.
  - The iGPU shares RAM and never takes low-RAM mode.
  - The PCIe link showed 2.5 GT/s x4 at idle; whether it trains up under load was not checked (**unverified**).
- **Suggestion for your tests:** start with a model that fits in 8 GB (Qwen3.5-9B Q4_K_M or smaller) to check the CUDA path and the tests that need weights. After that, try one of the smallest mid-size packs in low-RAM mode and measure.

## Housekeeping

- `LOCAL.md` (Japanese, facts only, git-ignored) records this machine's paths and quirks, as AGENTS.md requires.
- `NETWORK_MOE_RECON.md` was not written (done on the desktop).
- Logs: `~/.cache/xestrata-build/` (`llvm*.log`, `configure.log`, `build.log`, `ctest*.log`, `setup-check.txt`).
- `/run/user/1000/stay-on` and the `systemd-inhibit` locks were removed at the end. `claude-idle-off` does not exist on this laptop.
