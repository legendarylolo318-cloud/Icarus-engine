<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
<p align="center">
  <img src="docs/assets/banner.jpg" alt="Icarus: big models on two PCs. The Fall of Icarus by Peter Paul Rubens" width="100%">
</p>

# Icarus

<p align="center">
  <a href="#install">Install</a> | <a href="#add-a-second-pc">Add a second PC</a>
</p>
<p align="center">
  <a href="#documentation"><img src="https://img.shields.io/badge/Docs-read_the_guides-FFD93D?style=for-the-badge" alt="Documentation"></a>
  <a href="COPYING.LESSER"><img src="https://img.shields.io/badge/License-LGPL_3.0+-green?style=for-the-badge" alt="License: LGPL 3.0 or later"></a>
  <a href="https://github.com/MistVVK/XeStrata"><img src="https://img.shields.io/badge/Built_on-XeStrata-blueviolet?style=for-the-badge" alt="Built on XeStrata"></a>
  <a href="https://github.com/Niko1221/Strata"><img src="https://img.shields.io/badge/Original_engine-Strata-CD7F32?style=for-the-badge" alt="Original engine: Strata"></a>
</p>

**Run AI models that are too big for one PC, by adding a second one.**

A spare laptop on a network cable holds part of the model and does part of the work. Your main PC does the rest. You chat
in the browser or the terminal, or connect your coding agent. Mold your own set of wings.

Icarus is a modified [XeStrata](https://github.com/MistVVK/XeStrata), which is a port of
[Strata](https://github.com/Niko1221/Strata). Most of the engine is their work ([credits](#credits)).

> [!WARNING]
> Early software. The two-PC part works on the two machines below, but has not been tested on other hardware, and there is
> no ready-made download yet.

<table>
<tr><td><b>Two PCs, one model</b></td><td>Your PC and a spare one share the work. One is enough for models that fit it.</td></tr>
<tr><td><b>Private</b></td><td>The link between the PCs is encrypted, and only PCs you paired can use it.</td></tr>
<tr><td><b>Keeps going</b></td><td>If the helper goes away, the main PC carries on alone, more slowly.</td></tr>
<tr><td><b>Chat and agents</b></td><td>A browser app, a terminal chat, picture reading, and an API compatible with OpenAI's and Anthropic's.</td></tr>
<tr><td><b>More than text</b></td><td><a href="docs/IMAGE.md">Make pictures</a>, <a href="docs/TRANSLATE.md">translate</a>, make videos larger.</td></tr>
</table>

## How fast is it?

Two PCs, tokens per second while answering, eight 400-token replies (2026-12-02, one run per model):

| Model | Speed |
| --- | --- |
| Qwen3.8-Flash-Next UD-IQ4_XS (125B, 4-bit, 94 GB download) | 43 |
| Ornith-1.5-122B UD-IQ3_XXS (3-bit, 50 GB; installed from its GGUF files with `--gguf`) | 36 |

Qwen4-35B-A3B on the same PCs (2026-12-04, warm, with MTP drafting): 95 tokens/s with UD-Q4_K_XL, 74 with UD-Q8_K_XL
([every size](docs/MODELS.md#qwen4-35b-a3b)).

The PCs: a desktop (Radeon RX 9070 XT 16 GB, 31 GB RAM, Core Ultra 7 270K Plus) and a laptop (GeForce RTX 4060 8 GB,
about 15 GB RAM, i7-13620H), joined by a gigabit cable.

## What you need

| | Main PC | Helper PC (optional) |
| --- | --- | --- |
| System | Linux | Linux with systemd |
| GPU | Intel Arc, AMD RDNA2 or later, or NVIDIA; 12 GB of VRAM or more recommended | optional, its VRAM is used too |
| CPU | 64-bit with AVX2 | the same |
| RAM | 32 GB or more for the big models | the more, the better |
| Disk | an NVMe SSD, 60-110 GB a model | up to 64 GB for its cache (the default) |
| Network | a gigabit cable between the two, not Wi-Fi | |

Full requirements and the list of AMD GPUs: [INSTALL](docs/INSTALL.md).

**What has been tested with two PCs**

| | Main PC | Helper PC |
| --- | --- | --- |
| AMD GPU | RX 9070 XT | RX 7800 XT |
| NVIDIA GPU | RTX 3060 Ti | RTX 4060 Laptop |
| Intel GPU | not yet | not yet |
| AMD CPU | R7 5700G | not yet |
| Windows | does not work yet | does not work yet |
| A second GPU in one PC | not yet | RX 7800 XT/RTX 3060 Ti |
| Two or more helper PCs | not yet | |

XeStrata itself was tested on single PCs with Intel, AMD and NVIDIA GPUs.

## Install 

You need a current Linux: Ubuntu 26.04, Fedora 44, Arch, or newer.

Currrently no release packages so refer to Building from Source below:

### Building from Source

The setup script will automatically build the engine. For step by step compilation instrcutions refer to:
[COMPILE](docs/COMPILE.md).

```bash
git clone https://github.com/legendarylolo318-cloud/Icarus-engine.git
cd Icarus-engine
./setup.sh                # checks your PC, compiles, downloads a model and starts it
```

Setup offers to install the packages the build needs (it asks for your password). After the first run, `icarus` works
from any folder. The first run takes a while: 20 to 40 minutes to compile, plus the model's download. 

### Later: from the archive

Once there is a release, you won't need to compile:

1. Take the archive for your GPU from [Releases](../../releases): `icarus-free` for AMD and Intel, `icarus-contrib` for
   NVIDIA.
2. Unpack it and run `./install.sh` in the folder.
3. Run `icarus` to set a model up.

### Either way

Setup checks your PC and asks a few questions. Enter takes the recommended answer. If a GPU driver part is missing, it
prints the command that installs it. When the model is ready, your browser opens <http://127.0.0.1:8095>. Next time,
`icarus` starts the model right away.

| Command | What it does |
| --- | --- |
| `icarus` | start the model (the first time: set it up) |
| `icarus change` | add a model or change settings |
| `icarus add FILE` | add a model from GGUF files you already have |
| `icarus helper` | make this PC a helper and show its pairing code |
| `icarus connect` | connect this PC to a helper |
| `icarus share` | let other devices on your network use it, with a key |
| `icarus help` | this list; `icarus --help` lists every option |

- Packages, Podman and Windows: [INSTALL](docs/INSTALL.md).

## Add a second PC

The helper needs no model. It only lends its memory and GPU.

**1. On the helper**, start the helper and show a pairing code:

```bash
./setup.sh --helper on    # Compiles the engine and starts the helper
./setup.sh --helper pair # Shows the pairing code for the main
```

**2. On the main PC**, connect and type the code:

```bash
./setup --pair-helper HOST[:PORT] # IP and port optional as it will automatically detect instances on the network
```

Setup counts both PCs' memory and recommends a model that fits. From then on
it uses the helper by itself, and leaves it out for a model that runs faster without it.

More: [NET_EXPERTS](docs/NET_EXPERTS.md).

**A second graphics card in the same PC** needs nothing: setup finds it and uses it too, even if it's from another maker
(an NVIDIA card needs the contrib build).

**A third graphics card in the same pc** is experimental, codebase should support it but needs testing (maximum of two gpus in one pc during testing).

## Choosing a model

### Custom
If using a custom model, first check if Icarus engine can run the model
``` Bash 
./setup.sh --inspect /path/to/model/ # Can be a directory or gguf file
```
Once verified that Icarus engine can run the model, the following command will run the engine with the model
``` Bash
./setup.sh --family custom --gguf-dir /path/to/model/directory/ # Other flags
```

### Auto detect 
The setup.sh will pick a model that fits your RAM, your VRAM and the helper if you are unsure about what model to use. Some of the choices available are:

| Model | Good for |
| --- | --- |
| Qwen3.8-Flash-Next (125B), many versions and sizes | the best answers; 32 GB of RAM or more |
| Sync-XS (125B) | 24 GB of RAM |
| Inkling-2-Mini, SenseNova-Loop-9B | a single 12-24 GB card |
| Qwen3.5 2B | a small GPU, or none |

Full list of models and respective sizes: [MODELS](docs/MODELS.md).

## Use it
**If you chaged the host and port in the flags, replace the respective ip (127.0.0.1) and port (8095) to whatever value was passed in the flags**
- **Browser:** <http://127.0.0.1:8095>
- **Apps and coding agents:** an "OpenAI-compatible" provider at `http://127.0.0.1:8095/v1`, with any key and model name.
- **From a phone:** start it with `icarus share`, then open the address it prints. It shows the key to give your
  apps.
- **Watch the load** of both PCs: the Monitor tab in the browser, on a helper: `./setup.sh --helper status` in a terminal.

Every option: [DETAILS](docs/DETAILS.md#using-it). Something wrong? [TROUBLESHOOTING](docs/TROUBLESHOOTING.md).

## How it works

The model is a team of thousands of small specialists ("experts"). Each word needs only a few of them.

- The GPU keeps the most used experts, the RAM the next ones.
- The helper PC keeps the ones that would otherwise be read from the slow SSD.
- Each PC computes its own experts, so only small results cross the cable.
- A small draft model guesses the next words and the big one checks them. That makes it faster without changing the answer.

The long version: [DETAILS](docs/DETAILS.md#how-it-works).

## Documentation

| | |
| --- | --- |
| [COMPILE](docs/COMPILE.md) | compile it yourself, step by step: the main PC and a helper |
| [INSTALL](docs/INSTALL.md) | requirements, AMD GPUs, packages, Podman, Windows |
| [NET_EXPERTS](docs/NET_EXPERTS.md) | the helper PC |
| [MODELS](docs/MODELS.md) | every model and size |
| [TROUBLESHOOTING](docs/TROUBLESHOOTING.md) | when something goes wrong |
| [DETAILS](docs/DETAILS.md) | every option, speeds, internals |
| [IMAGE](docs/IMAGE.md), [TRANSLATE](docs/TRANSLATE.md), [LORA_TRAIN](docs/LORA_TRAIN.md) | pictures, translation, training |
| [MULTIGPU](docs/MULTIGPU.md), [BATCHING](docs/BATCHING.md) | several GPUs, several requests at once |
| [BUILD](docs/BUILD.md), [CONTRIBUTING](CONTRIBUTING.md) | for developers |

## Credits

Icarus stands on other people's work:

- **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and the Strata contributors: the original engine.
- **[XeStrata](https://github.com/MistVVK/XeStrata)** by MistVVK and the XeStrata contributors: the port to Intel, AMD and
  NVIDIA GPUs, the image engine, setup and much more. Icarus started from it on 2026-11-30.
- **llama.cpp / ggml, oneMath, intel/llvm** and others: [third_party](third_party/main/README.md), [NOTICE](NOTICE).
- **The painting** is *The Fall of Icarus* by Peter Paul Rubens (1636), in the public domain.
- **The models' authors**, named in [MODELS](docs/MODELS.md) and [DETAILS](docs/DETAILS.md#credits-and-licenses).

Neither project is responsible for Icarus. Please report Icarus's problems here, not to them.

What Icarus adds:

- the helper PC, with an encrypted link and pairing
- setup's automatic mode for the helper
- an installer that needs no administrator rights
- fixes for AMD GPUs that stalled when RAM ran low

## License

Free software under the [GNU LGPL, version 3 or later](COPYING.LESSER). Code from Strata and ggml / llama.cpp stays under
MIT, and other parts under their own licenses; [NOTICE](NOTICE) has the notices and an additional permission for GPU makers'
libraries. Each model has its own license.
