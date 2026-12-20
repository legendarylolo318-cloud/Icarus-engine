<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->

# A second PC as a helper

When a model doesn't fit one PC's VRAM and RAM, a second PC on the same wired network can hold part of it.

- **The main PC** (the host) runs the model.
- **The helper** holds the experts the main PC would otherwise read from its disk, and computes them.
- **Use a cable.** The main PC waits for the helper dozens of times per token. Over Wi-Fi the same PCs ran
  Qwen3.8-Flash-Next at about 9 tokens/s instead of about 25. If a laptop's cable comes loose, it carries on over Wi-Fi,
  and the main PC warns that the link is slow.
- **The link is encrypted** (TLS 1.3), and each PC only accepts PCs it was paired with. Still, keep port 5555 closed
  where you don't need it.
- **Images too.** The same helper can run part of each image (port 5557, the same pairing):
  [IMAGE](IMAGE.md#a-second-pc-as-a-helper).

## Start

`icarus` is the command of the packages and the archive. From the source, use `./setup.sh` instead.

### 1. Install Icarus on the helper

The helper needs no model, only the engine. Either:

- **From the source** (works today):

  ```bash
  git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
  cd Icarus-engine
  ```

- **From the portable archive** (once there is a release): unpack `icarus-free` (AMD, Intel) or `icarus-contrib`
  (NVIDIA) and run `./install.sh --helper`. It does steps 2 and 3 for you. Until a release, you can make the archive
  yourself ([BUILD](BUILD.md#the-portable-archive)).

### 2. Turn the helper on

```bash
icarus helper            # from the source the first time: ./setup.sh helper
```

- The first time from the source, this checks the PC and compiles the engine (20 to 40 minutes). It downloads no model.
- It makes a service that starts by itself when you log in, and prints the helper's address.
  On Linux it is a systemd user service; on Windows, an entry in the user's Run key that starts it in the background
  (its output is in `%LOCALAPPDATA%\xestrata\helper\helper.log`).
- It prints the command that opens the firewall, and the one that starts it before anyone logs in. It runs neither.
  On Windows the firewall's command is a `netsh` rule, for a Command Prompt run as administrator; the helper starts only
  when its user logs in.
- Then it shows a pairing code (step 3), so you can go straight to the main PC.

| To | Run |
| --- | --- |
| See whether it runs | `icarus helper status` (Windows: `icarus-cli helper status`) |
| Accept only some addresses | `icarus --helper on --helper-allow ADDRESS` |
| Stop it and remove the service | `icarus helper off` |
| Update it after a `git pull` | `./update.sh` (rebuilds what changed and restarts it) |

### 3. Show a pairing code

```bash
icarus helper pair
```

The code works for one main PC, for 10 minutes.

### 4. Connect from the main PC

```bash
icarus connect                    # finds the helper on this PC's network
icarus connect HELPER_ADDRESS     # or give its address
```

Setup checks the pairing and asks for the code the first time. Finding the helper tries port 5555 on each address of
this PC's network; neither PC announces itself. On a start, `icarus --net-helper ADDRESS` does the same without
setup's questions.

### What setup decides by itself

Without `--net-helper`, setup uses the helper you paired before, if it answers. It leaves the helper out when:

- the model fits this PC alone (it's faster without the network),
- the model is dense, runs on the CPU, or is split over several GPUs,
- the link is too slow to help (a round trip over 5 ms, or under 5 MB/s).

`--net-helper ADDRESS` uses it anyway. Setup also counts a paired helper's memory when it says which models fit.

| To | Run |
| --- | --- |
| Use the helper even when setup would not | `--net-helper ADDRESS` |
| Stop using the helper | `--net-helper no` |
| Only pair, without setting a model up | `--pair-helper ADDRESS` (or `find`) |

The address is remembered for that model. In the window, "Helper PC ..." has the buttons and the pairing; the address
and the encryption switch are under Advanced.

Or from the browser, with no console: the Monitor tab's **Helper PC** card. On a PC that runs Icarus, the card shows
the PC's pairing code (good for ten minutes, one main PC) and **Start helper service** / **Stop helper service** turn
this PC's helper service on and off; on the main PC, the same card pairs with a helper - **Pair** takes its address
and code, and **Scan LAN** finds helpers on this PC's network.

### Which PC should run the model

Setup tells you if the two PCs would work better the other way round. Each PC measures how fast it reads its RAM and
VRAM (`icarus-engine --machine-info` shows this PC's). From that, setup estimates both ways round how fast replies come,
and how fast a long prompt is read (the main PC reads long prompts alone).

| What it finds | What setup says |
| --- | --- |
| The helper is faster at both | the helper looks like the better main PC |
| One is faster at replies, the other at long prompts | both: the faster PC is better for chat, the one with more RAM for coding agents and long documents |
| Long prompts at least 1.2 times as fast the other way, replies about the same | that the other PC reads long prompts faster |

These are estimates, and setup changes nothing by itself. It doesn't measure the processors' computing. A helper of an
older version doesn't report its speeds, and setup then says nothing.

### By hand

On the helper:

```bash
icarus-net-worker --port 5555 --gpu-experts auto
```

Pair the two machines once. On the helper, with the worker running, this shows a code that is good for one host and 10 minutes:

```bash
icarus-net-worker --pair
```

On the host, type or paste it (upper or lower case, with or without dashes):

```bash
icarus-engine --net-pair HELPER:5555
```

Whoever has the code can pair, so do not send it over the network you are protecting.

The helper needs no model files. The host sends it the experts it is to hold, and the helper keeps them on its disk for the next time. One worker serves any model, one host at a time.

A helper that has the same model file can read that instead, and nothing is sent:

```bash
icarus-net-worker --model MODEL.gguf --port 5555 --gpu-experts auto
```

On the host, the usual engine options and:

```bash
--resident-experts --net-experts HELPER:5555
```

- `--gpu-experts N|auto`: experts in the helper's VRAM. Without it the helper uses its CPU alone.
- `--ram-gib G`: at most G GiB of experts in the helper's RAM. The default is the RAM that is free, less 2 GiB.
- `--keep-ram`: the experts stay in this machine's RAM after the host disconnects. The next start sends only the ones that are missing, after comparing hashes. The RAM stays in use until the worker stops or another model replaces them.
- `--offer-gib G`: of that RAM, at most G GiB for the experts as they are stored. The rest holds the most used ones in a layout the processor reads faster, 1.4 to 1.7 times the size (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS). It pays where the processor is slow for its memory: on one with AVX but no AVX2 an expert takes about two thirds of the time, on a fast quad-core with two memory channels nothing is gained.
  Of an expert without a gate (NemoChonk), only an IQ2_XXS down matrix is stored otherwise: by columns, 1.3 times the expert's size, so that the columns whose value is zero after the ReLU are skipped (81% of them in NemoChonk-Flash-422B; 1.55 times as fast on one thread of an AVX processor).
  Give it RAM that would be free anyway: with RAM taken from the second copies of the host's experts, the host was slower.
- `--workers N`: the helper computes on N threads and the one that reads the network. Leave that one a thread of its own: N as large as the number of hardware threads makes an expert take two to three times as long.
- `--allow ADDRESS[,ADDRESS...]`: only these IPv4 addresses may connect, besides being paired. `any` takes every address.
- `--cache DIR|off`: where received experts are kept. The default is `~/.cache/xestrata/experts` (Windows: `%LOCALAPPDATA%\xestrata\cache\experts`). With `off` they are sent at every load.
- `--cache-gib G`: at most G GiB there (default 64). The experts used longest ago are deleted first, and nothing is stored that would leave the disk less than 10 GiB free.
- `--no-keep-awake`: the helper may go to sleep while a host uses it. By default it blocks sleep from a model's loading until the host disconnects (Linux: `systemd-inhibit`). Closing a laptop's lid still puts it to sleep.
- `--mtp`: with `--model`, for a model whose file includes its MTP layer (Ornith-1.5-122B, for example). The host counts that layer. Without `--model` it is not needed.
- The worker holds nothing until a host connects, and gives its memory back when the host goes away.
- It serves one host at a time.

### With the model file or without

| | `--model` | Without it |
| --- | --- | --- |
| First load | From the helper's disk | Over the cable: 18.5 GiB took 210 to 246 s on 1 GbE |
| Later loads | The same | From the helper's cache: 24 to 31 s for that share; only experts it has not held before are sent |
| Disk on the helper | The model file | What the helper has held, at most `--cache-gib` |
| Several models | A worker and a port for each | One worker |

The replies are as fast either way. The host sends only plain native experts: a model whose experts are folded, rotated or latent is not served in either mode.

## This PC's other GPUs

Setup finds the other graphics cards of this PC and puts them to work by itself, where the model does not fit the first one. Each gets a helper of its own on this PC, which holds and computes the experts used most after those in the first card's VRAM. The cards may be of different makers, as long as the engine runs on each: the free build runs AMD and Intel cards, the contrib-llvm build NVIDIA's too.

- The server starts and stops these helpers with the model. They listen on 127.0.0.1 only, so nothing on the network reaches them, and they need no pairing.
- They use VRAM alone. The RAM stays the model's own.
- Setup leaves out cards with less than 4 GB, the processor's own graphics, and every card where image models are set up or the model is split over the GPUs ([MULTIGPU](MULTIGPU.md)).
- `--no-gpu-helpers` leaves the other cards out. In the model's config it is `"gpu_helpers"`, a list of PCI addresses.
- They go together with a helper on another PC.

## Several helpers

`--net-experts A:5555,B:5555` takes up to eight. The first in the list takes the most used experts, and what it has no room for goes to the next. A helper that cannot be used is left out with a warning, and one that goes away during a reply leaves the others working. `--net-helper` in setup takes one other PC.

## The main PC's RAM

The experts outside the main PC's VRAM go into its RAM and the helper's memory. How much RAM the main PC keeps free
depends on whether the two hold them all:

- They hold every expert, or all but 2 GiB: 4 GiB is kept free. The little that is left fits the file cache in there.
- More is left: 8 GiB is kept free, so that the file cache holds more of what is read from the disk.

Ornith's engine keeps a fifth of the RAM more where the GPU is not an Intel one. The engine's log has the numbers on the line "the
RAM copy beside the network worker". `--resident-budget-gib N` caps the copy, which can leave experts on the disk that
would have fitted: start without it. `--ram-reserve-mib N` keeps more free.

Ornith-1.5-122B UD-IQ3_XXS at 131,072 tokens of context, on a 31 GB PC with an RX 9070 XT and a 15 GB laptop with an
RTX 4060, came out 1.4 GiB over. With 4 GiB kept free instead of 8 it decoded 35.8 tokens/s against 27.4.

## Which experts stay in the first GPU

Qwen3.8-Flash-Next's engine learns from your use, with a saved profile. It counts which experts your replies used, and
the next start puts the most used ones in VRAM. With a helper nothing moves while the model runs (`--adapt-every 0`), so
the change shows at the next start. In one test, Qwen3.8-Flash-Next UD-IQ4_XS went from 43.8 to 46.6 tokens/s after ten
questions.

`XESTRATA_NET_HOT=1` also gives the most used of the remaining experts to a network helper's GPU (`0` turns it off). It's
on for this PC's other GPUs and off for another PC, where it was no faster (42.8 against 43.8 tokens/s over 1 GbE).

## Encryption and pairing

- Each machine makes a key and a certificate on first use, in `~/.config/xestrata/net` (Windows: `%APPDATA%\xestrata\net`; `XESTRATA_NET_DIR` sets another folder). Only its user may read it.
- Pairing writes the SHA-256 of the other machine's certificate into a list there: `hosts` on the helper, `helpers` on the host. To unpair a machine, delete its line, which counts at the next connection. Deleting the whole folder makes a new key, and every machine has to be paired again.
- The pairing code has 26 letters and digits (130 random bits) and is the key of a TLS 1.3 connection over which the certificates are exchanged. It cannot be guessed, so the number of tries is not limited.
- Handshakes run beside the host being served, at most 16 at once and 4 from one address, 5 seconds each. A machine that connects and says nothing keeps nobody out.
- Nothing announces itself on the network: you give the helper's address.

**Keep encryption on.** It costs about 1% of the speed: Qwen3.8-Flash-Next over 1 GbE ran at 20.5 tok/s with it and 20.7 without, over three pairs of runs. To turn it off all the same, on a network that is yours alone:

- on the helper `--insecure`, which then needs `--allow` when it has no model files,
- on the host `--net-experts-insecure`.

Both must have it off: with it off on one side only, the host does not start and says why. Without it anyone on the network can read what is sent, and only the address is checked. Each start warns about it.

A build without OpenSSL 3.0 or later has no encryption: it works with those options only.

## What is checked

| When | What is compared | If it differs |
| --- | --- | --- |
| On connecting | The model's shape, and a SHA-256 of every layer's tensor types and layout | The host does not start: the helper has another model or another quantization |
| After the helper has loaded its experts | The SHA-256 of one expert a layer and 16 more, as the helper holds them | The same |

With `--model` the whole file is not hashed, so a difference in experts outside the sample is not seen. Without it every expert is compared with the host's SHA-256, whether it came from the host or from the helper's cache. A damaged one in the cache is deleted and sent again.

## A slow link

The host measures the link when it connects, and the round trip every 30 seconds between replies. Over 1.5 ms a round trip, or under 40 MB/s, it warns in the engine's log and the server's output, and `net_helper` is `slow`. It says so when the link is fast again.

## When the helper goes away

- **During a reply**: the host computes the experts it was waiting for, and the reply goes on. From there it runs at the speed the host has alone, which can be several times slower.
- **A helper that stops answering**: the host waits 50 times the slowest reply it has seen lately, at least 3 seconds and at most 30. The first 100 requests get 10 seconds. `XESTRATA_NET_TIMEOUT_MS` sets a fixed limit.
- **Coming back**: the host tries again every few seconds in the background, has the helper load and check its experts, and takes it in between replies, never during one.
- **While nobody asks anything**: the engine checks the link every 2 seconds, so a helper that closed or came back is noticed without a request. A PC that lost its power or cable takes up to about a minute to notice.
- **No helper at the start**: the host starts without it and takes it in when it comes.
- **A host that vanishes**: the helper notices within about a minute and frees its memory.

The engine's log says when the helper is lost and when it is back. The server says it too, and `GET /v1/status` has `net_helper`: `online`, `slow`, `offline`, or null when no helper is configured. The server hears of a change between replies or while idle, not in the middle of a reply.

A host that loses its helper holds fewer experts in RAM than it would have chosen without one. If it stays away, restart the engine without `--net-experts`.

## Other options

- `--net-experts-fp32`: the rows on the wire as FP32. The default is FP16, half the bytes.
- `XESTRATA_NET_ACT=0`: the inputs as FP16 instead of in the layers' own 8-bit activation format.
- `--adapt-every` defaults to 0 with a helper.

## Prompts

**Short messages** (up to 256 tokens) go the same way as the reply, so the helper computes its experts for them too. The
engine measures which way is cheaper on each PC and takes it; its log says up to how many tokens. On the two test PCs, a
short question's prompt went from about 1.5 s to 0.6 s.

**Long prompts** are read on the main PC alone. Each chunk (8,192 tokens or more) uses nearly every expert, and sending
them all over gigabit would take longer than reading them from an NVMe SSD. The experts come from VRAM, then RAM, then
the disk. So the more free RAM the main PC has, the faster long prompts go. A 17,000-token prompt took about a minute
on a 31 GB main PC, almost all of it reading the SSD.

## Watching the helpers

The web app's Monitor tab and `icarus monitor` in a terminal show each helper beside this PC: its processor, RAM, and
the GPU that holds experts (load, VRAM, temperature, power). The main PC asks for a reading at most every two seconds,
a few hundred bytes. A helper older than this version gives none and keeps working.

## Limits

- A long prompt is read on the main PC, which needs the whole model file.
- It does not go with a layer split over several GPUs.
- The helper on this PC's second GPU was run with one AMD card standing in for both. Two cards of different makers have not been run together.
- Windows: the helper's 7z build carries `icarus-net-worker.exe` and OpenSSL; running it there has not been checked.
