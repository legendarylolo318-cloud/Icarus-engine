<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# When something goes wrong

**My PC froze or got very slow the first time it started.**
It is loading the model into RAM and working out how many experts the GPU holds. Don't close the window; wait.
Still frozen after 10 minutes? Restart the PC, close other programs and try again. If it keeps happening, pick a
smaller size (Q2_0 or IQ2_XS).

**It stopped while downloading or installing.**
Run `icarus` again. It continues where it stopped.

**The helper PC is not found.**

- On the helper, `icarus --helper status` says whether it runs.
- Open its firewall with the command that `--helper on` printed (port 5555).
- On the main PC, give the helper's address instead of `find`: `--net-helper 192.168.1.20`.
- Use a cable. Wi-Fi is much slower.

More: [NET_EXPERTS](NET_EXPERTS.md).

**The Monitor shows no row for the helper.**
The helper runs an older version, which does not report its load. Update it (`./update.sh` there). It keeps working
either way.

**It says it cannot find or use the GPU.**
Run `icarus --setup`: it says what is missing and the command that installs it.

- NVIDIA GPUs run with the contrib-llvm packages only. For an AMD GPU, check also that it is one
  [Icarus runs on](INSTALL.md#amd-gpus).
- Check that your user can open the GPU's device (`/dev/dri/renderD*`, and `/dev/kfd` for an AMD GPU; the `render`
  group).
- The name shown is the card's product name. If no model number appears, `icarus --check` also prints its PCI
  address.
- If the OS does not see a discrete GPU, check Above 4G Decoding and Re-Size BAR in the BIOS.

**Ubuntu's kernel has the broken SVM change.**
Ubuntu 26.04's 7.0.0 kernels from ABI 40 on, with the xe driver, break pages the GPU moves. When that applies,
the start log and About show a notice. Use Fedora 44 or 45, or a kernel with the fix. A container runs on the
host's kernel, so Podman is no escape.

**Setup says the Intel driver or IGC is old, or a VRAM allocation was refused.**
Some versions of Intel's GPU driver and IGC refuse allocations or run slower. Update them the way setup shows (Intel's
graphics PPA, Fedora 44 or 45, or Podman). The engine retries a refused allocation in smaller pieces. If the card stays
stuck, restart the PC.

**It says XMX cannot be used.**
It still runs, but reading the prompt takes about 1.6 times as long.

**It is very slow and the disk light stays on.**
The RAM is not enough, so it keeps reading the model from the disk. Close other programs, add a helper PC, or pick a
smaller size.

**An answer stopped with "the engine stopped unexpectedly".**
Usually too little RAM. Send your message again: the engine starts again by itself. If it keeps happening, close
other programs.

**Port 8095 is already in use.**
Icarus is probably running already: look for its window. Or choose another port: `icarus --port 8081`.

**The prompt exceeds the context.**
Start a new conversation, or choose a longer context with `icarus --setup`.

**Still stuck?**

- The [full troubleshooting table](DETAILS.md#troubleshooting), and for pictures [IMAGE](IMAGE.md#when-something-goes-wrong).
- An AI agent that can use your terminal can follow [DIAGNOSE](DIAGNOSE.md): give it that page and your symptoms.
- Open an issue in this repository with the report. Remove passwords, keys and personal details first.
