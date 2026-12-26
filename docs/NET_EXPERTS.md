<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Using a Second PC as a Helper

When a model doesn't fit in one PC's VRAM and RAM, a spare PC on the same wired network can hold and compute part of it.

> **Jump to:** [Quick Setup](#start) · [Automatic Behavior](#what-setup-decides-by-itself) · [Extra GPUs in One PC](#this-pcs-other-gpus) · [Security &amp; Encryption](#encryption-and-pairing) · [Disconnections &amp; Monitoring](#when-the-helper-goes-away) · [Manual / Advanced CLI](#by-hand)

### How it works in 4 bullets
- **Main PC (host):** Runs the model and handles your chat.
- **Helper PC:** Holds experts that would otherwise spill to the main PC's SSD, and computes them locally so only small results cross the cable.
- **Wired Ethernet strongly recommended:** Over Wi-Fi, latency cuts speeds roughly in half (e.g., ~9 tok/s vs ~25 tok/s). If a laptop cable unplugs, it falls back to Wi-Fi with a warning.
- **Encrypted &amp; private:** Uses TLS 1.3 and explicit one-time pairing codes. Also supports [image generation helpers](IMAGE.md#a-second-pc-as-a-helper) (port `5557`).

---

## Start

*(Use `./setup.sh` instead of `icarus` if running directly from a source checkout.)*

### 1. Install Icarus on the helper
The helper needs **no model files**, only the engine:
- **From source:**
  ```bash
  git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
  cd Icarus-engine
  ```
- **From a portable archive:** Unpack `icarus-free` (AMD/Intel) or `icarus-contrib` (NVIDIA) and run `./install.sh --helper` (this handles steps 2 and 3 automatically).

### 2. Start the helper &amp; get a pairing code
```bash
icarus helper            # from source the first time: ./setup.sh helper
```
- First time from source compiles the engine (20–40 min) without downloading any models.
- Installs a login service (`systemd` user service on Linux; Run key on Windows with logs in `%LOCALAPPDATA%\xestrata\helper\helper.log`).
- Prints the firewall command for port `5555` (run it if you have a firewall).
- Displays a one-time pairing code valid for **10 minutes**.

| Helper command | What it does |
| --- | --- |
| `icarus helper status` | Check if the service is running *(Windows: `icarus-cli helper status`)* |
| `icarus helper pair` | Generate a new 10-minute pairing code |
| `icarus helper on --helper-allow IP` | Restrict connections to specific IP addresses |
| `icarus helper off` | Stop and remove the helper service |
| `./update.sh` | Rebuild and restart after `git pull` |

### 3. Connect from the main PC
```bash
icarus connect                    # auto-discover on LAN
icarus connect 192.168.1.20       # or specify the helper's IP
```
Enter the pairing code when prompted.

> [!TIP]
> **Prefer the browser UI?** Open the **Monitor** tab and use the **Helper PC** card to start/stop the helper service, view its pairing code, **Scan LAN**, or **Pair**.

---

## What setup decides by itself

Once paired, setup uses the helper automatically and counts both PCs' memory when recommending models. It skips the helper automatically when:
- The model already fits on the main PC alone (faster without network hops).
- The model is dense, CPU-only, or split across multiple GPUs.
- The network link is too slow (>5 ms round trip or <5 MB/s).

| Override | Flag |
| --- | --- |
| Force using a helper | `--net-helper ADDRESS` |
| Disable the helper | `--net-helper no` |
| Pair only (without model setup) | `icarus pair [ADDRESS]` *(or `--pair-helper ADDRESS`)* |

### Which PC should be the main PC?
Setup measures RAM/VRAM speed on both PCs (`icarus-engine --machine-info`) and tells you if swapping roles would be faster:
- **Helper faster at both:** Setup suggests making the helper your main PC.
- **Mixed (one faster at chat, one faster at long prompts):** Faster GPU/RAM wins for chat; more RAM wins for coding agents and long documents (long prompts are read on the main PC alone).

---

## This PC's other GPUs

If your main PC has a **second graphics card** (4 GB+ VRAM, any supported vendor — even mixed vendors with `contrib-llvm`), setup automatically runs a local loopback helper (`127.0.0.1`, no pairing needed) to hold extra experts in its VRAM.

- Uses VRAM only (RAM stays with the main engine).
- Ignores integrated GPUs, cards under 4 GB, and GPUs already assigned to image models or [multi-GPU layer splits](MULTIGPU.md).
- Can be combined with a helper on another PC.
- Disable with `--no-gpu-helpers` (or edit `"gpu_helpers"` in the model config).

### Multiple helper PCs (up to 8)
You can combine up to **8 helper PCs** at once:
1. Run `icarus helper` on each helper PC.
2. Pair each one from the main PC with `icarus pair <IP>`.
3. Pass them comma-separated to the engine (or in your model config's `"args"`):
   ```bash
   --net-experts 192.168.1.20:5555,192.168.1.21:5555,192.168.1.22:5555
   ```
Earlier helpers in the list get the hottest experts. If one helper disconnects, the rest keep running.

---

## Encryption and pairing

- **Keys:** Generated automatically on first use in `~/.config/xestrata/net` (`%APPDATA%\xestrata\net` on Windows; override with `XESTRATA_NET_DIR`).
- **Unpairing:** Delete the machine's line from `hosts` (on helper) or `helpers` (on main PC). Deleting the folder resets all pairings.
- **Overhead:** TLS 1.3 costs ~1% speed. Keep it on.

<details>
<summary>Disabling encryption (trusted isolated LAN only) &amp; integrity checks</summary>

- To disable TLS on an isolated network (or builds without OpenSSL 3.0+), pass **both** `--insecure --allow IP` on the helper and `--net-experts-insecure` on the host.
- **Integrity checks on connect:** The host verifies model shape, layer layout SHA-256, and expert checksums. Any corrupted cached expert on the helper is automatically deleted and re-sent.

</details>

---

## When the helper goes away

Icarus handles helper disconnects gracefully:
- **Mid-reply:** The main PC computes the remaining experts itself and finishes the answer (more slowly).
- **Reconnect:** The main PC retries in the background every few seconds and brings the helper back **between** replies.
- **Offline at start:** The main PC starts alone and connects whenever the helper comes online.
- **Slow link warnings:** Round trips >1.5 ms or throughput <40 MB/s log a warning and set `net_helper: "slow"` in `GET /v1/status`.

### Monitoring
Watch CPU, RAM, GPU load, VRAM, temperature, and power for all helpers live in the browser **Monitor** tab or via `icarus monitor`.

---

## Prompts &amp; Limits

- **Short prompts (≤256 tokens):** Shared with the helper just like generation (e.g., ~1.5 s → 0.6 s on test hardware).
- **Long prompts:** Read on the main PC alone (NVMe SSD is faster than sending every expert over 1 GbE), so the main PC still needs the full model file.
- **Limits:** Cannot combine with multi-GPU layer splitting; Windows helper builds are not yet verified end-to-end.

---

## By hand

<details>
<summary>Manual CLI commands, worker flags, and tuning knobs</summary>

### Starting manually
```bash
# 1. On the helper (no model files needed — host sends & caches experts)
icarus-net-worker --port 5555 --gpu-experts auto

# Or if the helper already has the model file locally:
icarus-net-worker --model MODEL.gguf --port 5555 --gpu-experts auto

# 2. Pair once (on helper, then on host)
icarus-net-worker --pair
icarus-engine --net-pair HELPER:5555

# 3. On the main PC, add to your usual engine flags:
--resident-experts --net-experts HELPER:5555
```

### Worker flags (`icarus-net-worker`)

| Flag | Purpose |
| --- | --- |
| `--gpu-experts N\|auto` | Hold experts in the helper's VRAM (omit for CPU-only) |
| `--ram-gib G` | Cap helper RAM used for experts (default: free RAM minus 2 GiB) |
| `--keep-ram` | Keep experts in helper RAM across host reconnects (next load sends only diffs) |
| `--offer-gib G` | Reserve extra helper RAM for faster repacked CPU layouts (helps AVX1/slower CPUs) |
| `--workers N` | Compute threads (leave at least 1 thread free for network I/O) |
| `--allow IP[,IP...]` | Restrict allowed client IPv4 addresses (`any` allows all paired hosts) |
| `--cache DIR\|off` | Expert cache folder (default `~/.cache/xestrata/experts`) |
| `--cache-gib G` | Max disk cache size in GiB (default `64`; always leaves ≥10 GiB free) |
| `--no-keep-awake` | Allow helper PC to sleep while serving (default blocks sleep via `systemd-inhibit`) |
| `--mtp` | Use with `--model` when the GGUF includes an MTP layer |

### Extra host tuning options
- `--net-experts-fp32`: Send activations in FP32 instead of default FP16.
- `XESTRATA_NET_ACT=0`: Send FP16 inputs instead of native 8-bit activations.
- `XESTRATA_NET_HOT=1`: Place hot non-VRAM experts on a network helper's GPU (default on for local GPU helpers, off for remote helpers).
- `XESTRATA_NET_SPEEDS=0`: Do not keep the helpers' measured speeds. By default each helper's time per expert is learned from its answers, its GPU's apart from its RAM's, kept in `~/.cache/icarus/net_speeds/`, and used for the split at the next start.
- `XESTRATA_NET_KEEP_MS`: What the helpers already hold is kept unless another split saves more than this many ms a token (default `0.3`), plus 0.05 ms for each GiB they would have to load.
- `XESTRATA_NET_PARTS=0,8,8,12`: Off by default. A share for each helper, in `--net-experts` order: the helpers with a share above 0 compute each of their experts together, each its part, and a helper with 0 keeps whole experts. For CPU-only helpers of similar speed whose RAM holds the parts; experts that do not fit stay whole on the one with the most RAM. The parts' sums round differently from a whole expert's, so an answer can differ in its last digits (do not combine it with `XESTRATA_EXACT=1`). While one of these helpers is away, this PC computes all of their experts itself, from its files where its RAM does not hold them, which is much slower. NemoChonk-Flash-422B over a laptop and three CPU servers: 26 -> 32 tok/s, a 3,698-token prompt 42 -> 34 s, with `XESTRATA_RAM_ADAPT=0`. With `XESTRATA_RAM_ADAPT` the second copies of this PC's own experts go to these helpers in parts as well, as far as all of them have the room (raise a helper's `--ram-gib` and `--offer-gib` together): NemoChonk-Flash with `XESTRATA_RAM_ADAPT=4` and about 850 of them wrote 35.5 tok/s on subjects its profile did not know, against 33.7 without, and read an 8,200-token prompt 8 to 10% slower.
- `XESTRATA_NET_LEND=0.082,0.058,0.33`: Off by default, for use with `XESTRATA_NET_PARTS` and `XESTRATA_RAM_ADAPT`. While an answer is written, the helpers with parts also compute some of this PC's own experts, in the layers where this PC's processor would end last; they have second copies of them already. The three times, in ms: this PC's for an expert, the helpers' for an expert together, and their round trip. The choice depends on these numbers and the routed experts only, not on measured times. NemoChonk-Flash-422B over six PCs, 16 chats, one run each: 38.3 -> 39.4 tok/s.
- `XESTRATA_DRAFT_KEEP=N`: The MTP drafter computes only its N highest-ranked experts, plus those in VRAM (default all). Only the drafts change: the whole model still checks each one.
- `XESTRATA_DRAFT_NEAR=1`: The MTP drafter leaves out the experts this PC does not hold in VRAM or RAM. `2`: only those from the third highest rank on that no helper's GPU holds either.
- `XESTRATA_NET_TIMEOUT_MS`: Override adaptive helper timeout (default 3–30 s).
- `--resident-budget-gib N` / `--ram-reserve-mib N`: Control how much RAM the main PC reserves (default keeps 4 GiB free when everything fits, 8 GiB otherwise).

</details>
