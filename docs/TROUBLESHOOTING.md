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
Check on it with `icarus --helper status`, and open its firewall with the command that prints. Use a cable: Wi-Fi is much
slower. See [NET_EXPERTS](NET_EXPERTS.md).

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

**Setup says the driver or IGC is old; a VRAM allocation was refused.**
Some versions of Intel's GPU driver and IGC refuse allocations or run slower. Update them the way setup shows
(Intel's graphics PPA, Fedora 44 or 45, or Podman). When an allocation is refused, the engine allocates again in
smaller pieces; if the card stays in that state, restart the PC.

**It says XMX cannot be used; it is very slow and the disk light stays on.**
Without XMX it still runs, but prefill takes about 1.6 times as long. A disk light that stays on means the RAM is
not enough: close other programs or pick a smaller size.

**An answer stopped with "the engine stopped unexpectedly".**
Usually too little RAM. Send your message again: the engine starts again by itself. If it keeps happening, close
other programs.

**Port 8095 is already in use; the prompt exceeds the context.**
In the first case Icarus is probably already running: look for its window, or choose another port with
`icarus --port 8081`. In the second, start a new conversation or choose a longer context with `--setup`.

**Still stuck?**
See the [full troubleshooting table](DETAILS.md#troubleshooting) (for image generation,
[IMAGE](IMAGE.md#when-something-goes-wrong)). Give an LLM agent that can use your terminal the
[recovery and diagnosis instructions](DIAGNOSE.md) and your symptoms.
If developer help is needed, open an issue in this repository with the report, after removing secrets and personal
information.
