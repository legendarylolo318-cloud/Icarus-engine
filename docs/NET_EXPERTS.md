<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->

# A second machine as a helper (--net-experts)

A model whose experts do not fit one machine's VRAM and RAM can keep some of them on another machine on the same wired network. The host runs the model; the helper (the worker) holds the experts the host would otherwise read from its disk, and computes them.

**Use a cable.** The host waits for the helper dozens of times a token. Over Wi-Fi the same machines ran Qwen3.8-Flash-Next at about 9 tok/s instead of about 25. A laptop whose cable comes loose can go on over Wi-Fi with the same address: the host measures the link and warns (below).

**The link is encrypted and paired.** It is TLS 1.3, and each machine takes a connection only from a machine it was paired with. Still, keep the port closed where you do not need it: a flood of connections from many addresses can slow the pairing and the connecting of a host.

## Start

### With setup (Linux with systemd)

`icarus` is the packages' command; from the source it is `./setup.sh`.

The easiest way to install it on any current Linux (Ubuntu 26.04, Fedora 44, Arch or newer; glibc 2.43) is the portable archive, which needs no administrator rights: unpack it, and run `./install.sh` in it. On a PC that is to be a helper, `./install.sh --helper` installs it, turns the helper on and shows the pairing code. There is an archive for AMD and Intel GPUs (`icarus-free`) and one for NVIDIA's (`icarus-contrib`). `./install.sh --uninstall` takes it out again. Icarus has published no release yet: until then, make the archive yourself ([BUILD.md](BUILD.md#the-portable-archive)) or set the helper up from the source.

#### A helper from the source

The helper needs no model, only the engine, which setup compiles:

```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
./setup.sh --helper on
```

Where this PC has no engine yet, `--helper on` first does what a model's setup does before the model: it checks the PC (the GPU, its access, the distribution packages the build needs, with the command that installs any that are missing) and compiles the engine for the GPU (20 to 40 minutes, once). Nothing is downloaded but the Python packages and the compiler's sources. It then turns the helper on as below. After a `git pull`, `./update.sh` compiles what changed and restarts the helper.

On the helper, with Icarus installed (no model is needed):

```bash
icarus --helper on
```

This makes a service of your user that starts by itself when you log in, and shows the helper's address. It says the commands for the firewall, and for starting before anyone logs in, but runs neither. `--helper status` shows the state, `--helper off` takes the service out, and `--helper-allow ADDRESS` with `--helper on` lets only those addresses connect. Then show a pairing code:

```bash
icarus --helper pair
```

On the host, when you set the model up or start it:

```bash
icarus --net-helper HELPER_ADDRESS
```

Instead of an address, `--net-helper find` looks for the helper on this PC's own network (it tries port 5555 on each address there, and neither PC announces itself); `--pair-helper find` does the same.

Without `--net-helper`, setup takes the helper you paired before when it answers. It leaves it out when the model fits this PC alone (a model that does not need the network is faster without it), when the model is dense, runs on the CPU or is split over several GPUs, and when the link is too slow to help (a round trip over 5 ms or under 5 MB/s: an estimate). `--net-helper ADDRESS` takes it in spite of the size or the link.

The address is remembered for that model. Setup checks the pairing and asks for the code. `--net-helper no` takes the helper out again, and `--pair-helper ADDRESS` only pairs. In the window, "Helper PC ..." has the helper's buttons and the pairing, and the address and the encryption switch are under Advanced.

Setup counts the memory of a paired helper that answers when it says which models fit and picks the RAM mode.

### Which PC should run the model

Both PCs measure how fast their processor reads RAM and their GPU reads VRAM (`icarus-engine --machine-info` shows this PC's). From that and how much each holds, setup estimates two things both ways round: how fast the replies are, and how fast a long prompt is read (the main PC reads it alone, so the one that holds more of the experts in VRAM and RAM reads it faster).

- Both favour the helper (replies at least 1.2 times as fast, long prompts no slower): setup says the helper looks like the better main PC.
- They disagree: setup says both. A faster PC with less RAM answers faster and reads long prompts more slowly. It is the better main PC for chat; the one with more RAM is better for coding agents and long documents.
- Long prompts at least 1.2 times as fast the other way round, replies about the same: setup says so.

These are estimates, and setup changes nothing by itself: the model's files are on this PC. It does not measure the processor's computing. A helper of an older version does not report its speeds, and setup then says nothing.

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

## Which experts stay in the first GPU

With a saved profile, Qwen3.8-Flash-Next's engine learns from your own use: the counts of the experts your replies used are mixed into the profile, and the next start puts the most used ones into the VRAM. A model with a helper moves nothing while it runs (`--adapt-every 0`), so this takes effect at the next start. In one run of eight questions, Qwen3.8-Flash-Next UD-IQ4_XS went from 43.8 to 46.6 tok/s after ten other questions.

`XESTRATA_NET_HOT=1` gives the most used of the remaining experts to the GPU of a helper on the network too, `0` turns it off. It is on for this PC's other GPUs and off for another PC, where it was measured no faster (42.8 against 43.8 tok/s over 1 GbE).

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
- **While nobody asks anything**: the server's engine looks at the link every 2 seconds, so a helper that closed or came back is noticed without a request. A machine that lost its power or its cable takes up to about a minute.
- **No helper at the start**: the host starts without it and takes it in when it comes.
- **A host that vanishes**: the helper notices within about a minute and frees its memory.

The engine's log says when the helper is lost and when it is back. The server says it too, and `GET /v1/status` has `net_helper`: `online`, `slow`, `offline`, or null when no helper is configured. The server hears of a change between replies or while idle, not in the middle of a reply.

A host that loses its helper holds fewer experts in RAM than it would have chosen without one. If it stays away, restart the engine without `--net-experts`.

## Other options

- `--net-experts-fp32`: the rows on the wire as FP32. The default is FP16, half the bytes.
- `XESTRATA_NET_ACT=0`: the inputs as FP16 instead of in the layers' own 8-bit activation format.
- `--adapt-every` defaults to 0 with a helper.

## Prompts

A short new message (up to 256 tokens) goes through the same path as the reply, so the helper computes the experts it
holds. Both engines measure, on each PC, what a short read costs that way and what it costs through the batched prompt
path, and take the cheaper one; the engine's log says up to how many tokens the first is taken. On the two test PCs a
short question's prompt went from about 1.5 s to 0.6 s.

A long prompt is read on the main PC. Each chunk of it (8,192 tokens or more) uses nearly every expert, and over a
gigabit link sending each expert's tokens to the helper and back would take longer than reading the expert from an NVMe
SSD. The experts come from VRAM, then from the RAM copy, then from the file through the page cache. The more RAM the main
PC has free, the more of them stay in RAM, and the engine takes larger chunks (fewer passes over the experts) where the
RAM allows them. A 17,000-token prompt took about a minute on a 31 GB main PC, almost all of it reading the SSD.

## Watching the helpers

The web app's Monitor tab and `icarus monitor` in a terminal show each helper beside this PC: its processor, RAM, and
the GPU that holds experts (load, VRAM, temperature, power). The main PC asks for a reading at most every two seconds,
a few hundred bytes. A helper older than this version gives none and keeps working.

## Limits

- A long prompt is read on the main PC, which needs the whole model file.
- It does not go with a layer split over several GPUs.
- The helper on this PC's second GPU was run with one AMD card standing in for both. Two cards of different makers have not been run together.
- Windows: the code has a Winsock branch that has not been compiled.
