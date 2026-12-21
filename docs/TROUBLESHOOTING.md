<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Troubleshooting

Quick fixes for the most common problems.

> **Jump to:** [Startup & Freezing](#startup--freezing) · [Helper PC & Network](#helper-pc--network) · [GPU & Drivers](#gpu--drivers) · [Speed & Memory](#speed--memory) · [Ports & Context](#ports--context) · [Still Stuck?](#still-stuck)

---

## Startup & Freezing

### My PC froze or got very slow the first time it started
- **Why:** Icarus is loading the model into RAM and measuring how many experts fit in VRAM.
- **Fix:** Don't close the window — wait a few minutes. If it is still frozen after 10 minutes, restart your PC, close other programs, and try again. If it keeps happening, pick a smaller quantization (such as `Q2_0` or `IQ2_XS`).

### It stopped while downloading or installing
- **Fix:** Run `icarus` again. Downloads and setup resume automatically where they left off.

### An answer stopped with "the engine stopped unexpectedly"
- **Why:** Usually out of RAM.
- **Fix:** Send your message again — the engine restarts automatically. If it keeps happening, close other memory-heavy programs or switch to a smaller model size.

---

## Helper PC & Network

### The helper PC is not found
Check these in order:
1. On the **helper PC**, check if the service is running:
   ```bash
   icarus --helper status
   ```
2. Open **port 5555** in the helper's firewall (use the exact command `icarus helper` printed).
3. On the **main PC**, pass the helper's IP address directly:
   ```bash
   icarus connect 192.168.1.20
   ```
4. Use a **wired Ethernet cable** — Wi-Fi is much slower and can drop out.

For full helper setup details, see [NET_EXPERTS.md](NET_EXPERTS.md).

### The Monitor shows no row for the helper
- **Why:** The helper is running an older version that doesn't report hardware stats.
- **Fix:** Run `./update.sh` on the helper PC. (It will still keep working in the meantime.)

---

## GPU & Drivers

### It says it cannot find or use the GPU
Run `icarus change` — it checks your system and prints the exact install command for any missing packages.

Also check:
- **NVIDIA:** Requires the `contrib-llvm` package (not `free`).
- **AMD:** Make sure your card is on the [supported AMD GPU list](INSTALL.md#amd-gpus).
- **Permissions (Linux):** Your user needs access to `/dev/dri/renderD*` (and `/dev/kfd` on AMD):
  ```bash
  sudo usermod -aG render $USER
  ```
  Log out and back in after running this.
- **BIOS:** For discrete GPUs, enable **Above 4G Decoding** and **Re-Size BAR**, and turn **CSM off**.
- **Missing model name:** Run `icarus --check` to see the GPU's PCI address and detected name.

### Ubuntu 26.04 kernel SVM warning (Intel `xe` driver)
- **Why:** Ubuntu 26.04 `7.0.0` kernels (ABI 40+) break GPU-migrated pages on the Intel `xe` driver. When affected, a notice appears in the start log and About page.
- **Fix:** Use **Fedora 44 or 45**, or a kernel with the fix. *(Podman containers share the host kernel, so running in a container does not avoid this.)*

### Intel driver or IGC is old, or VRAM allocation was refused
- **Fix:** Update your Intel GPU driver and IGC using the command setup prints (Intel graphics PPA, Fedora 44/45, or Podman). Icarus automatically retries refused allocations in smaller chunks; if the GPU stays stuck, reboot.

### It says XMX cannot be used
- **Impact:** Everything still works, but prompt reading (prefill) takes about 1.6x longer.

---

## Speed & Memory

### It is very slow and the disk light stays on
- **Why:** The model doesn't fit in RAM, so Icarus is streaming experts from your SSD on every token.
- **Fix:** Close other programs, add a [helper PC](NET_EXPERTS.md), or pick a smaller model quantization.

---

## Ports & Context

### Port 8095 is already in use
- **Why:** Icarus is probably already running (check your browser or system tray).
- **Fix:** Either use the running instance, or start on another port:
  ```bash
  icarus --port 8081
  ```

### The prompt exceeds the context
- **Fix:** Start a new conversation, or increase the context length with `icarus change`.

---

## Still Stuck?

- **More edge cases:** See the [full troubleshooting table](DETAILS.md#troubleshooting), or [IMAGE.md](IMAGE.md#when-something-goes-wrong) for image generation issues.
- **Using an AI coding agent?** Hand it [DIAGNOSE.md](DIAGNOSE.md) along with your symptoms so it can collect a clean diagnostic report.
- **Open an issue:** Post a report in this repository's Issues tab. *Strip out any passwords, API keys, or personal paths first.*
