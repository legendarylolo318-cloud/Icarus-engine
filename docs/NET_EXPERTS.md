<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->

# A second machine as a helper (--net-experts)

A model whose experts do not fit one machine's VRAM and RAM can keep some of them on another machine on the same wired network. The host runs the model; the helper (the worker) holds the experts the host would otherwise read from its disk, and computes them.

**Use a cable.** The host waits for the helper dozens of times a token. Over Wi-Fi the same machines ran Qwen3.8-Flash-Next at about 9 tok/s instead of about 25. A laptop whose cable comes loose can go on over Wi-Fi with the same address: the host measures the link and warns (below).

**Use it on a network you trust.** The link has no encryption and no login yet: what is sent can be read, and `--allow` compares addresses only, which another machine on the network can take. Keep the port closed on shared networks.

## Start

On the helper, with the host's address:

```bash
xestrata-net-worker --allow HOST_ADDRESS --port 5555 --gpu-experts auto
```

The helper needs no model files. The host sends it the experts it is to hold, and the helper keeps them on its disk for the next time. One worker serves any model, one host at a time.

A helper that has the same model file can read that instead, and nothing is sent:

```bash
xestrata-net-worker --model MODEL.gguf --port 5555 --gpu-experts auto
```

On the host, the usual engine options and:

```bash
--resident-experts --net-experts HELPER:5555
```

- `--gpu-experts N|auto`: experts in the helper's VRAM. Without it the helper uses its CPU alone.
- `--ram-gib G`: at most G GiB of experts in the helper's RAM. The default is the RAM that is free, less 2 GiB.
- `--allow ADDRESS[,ADDRESS...]`: the hosts that may connect, as IPv4 addresses. Required without `--model`; `any` takes every host.
- `--cache DIR|off`: where received experts are kept. The default is `~/.cache/xestrata/experts` (Windows: `%LOCALAPPDATA%\xestrata\cache\experts`). With `off` they are sent at every load.
- `--cache-gib G`: at most G GiB there (default 64). The experts used longest ago are deleted first, and nothing is stored that would leave the disk less than 10 GiB free.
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

## Limits

- A prompt is read on the host, which needs the whole model file.
- It does not go with a layer split over several GPUs.
- Windows: the code has a Winsock branch that has not been compiled.
