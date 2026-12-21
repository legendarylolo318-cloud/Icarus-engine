<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Icarus Documentation

New to Icarus? Start with the [main README](../README.md) for the quick overview, then pick a guide below.

---

## Getting Started

| Guide | What's inside |
| --- | --- |
| [Install Guide](INSTALL.md) | Hardware requirements, supported AMD/Intel/NVIDIA GPUs, packages, Podman, and Windows |
| [Compile from Source](COMPILE.md) | Step-by-step build walkthrough for a main PC and a helper PC |
| [Choosing a Model](MODELS.md) | Model sizes, RAM/VRAM needs, and real-world speeds for Qwen4, Ornith-1.5, and Qwen3.8 |
| [Troubleshooting](TROUBLESHOOTING.md) | Quick fixes for freezes, GPU detection, helper pairing, and slow speeds |

## Multi-PC & Multi-GPU

| Guide | What's inside |
| --- | --- |
| [Second PC (Helper)](NET_EXPERTS.md) | Pair a spare PC over Ethernet to pool memory and GPU power |
| [Multiple GPUs](MULTIGPU.md) | Splitting a model across two or more GPUs in the same machine |
| [Batching & Concurrency](BATCHING.md) | Running multiple requests at once with parallel slots |
| [Swarm Mode](SWARM.md) | Running several agents of the same model side by side |

## Extra Features

| Guide | What's inside |
| --- | --- |
| [Image Generation](IMAGE.md) | Generating and editing images locally (and with a helper PC) |
| [Translation](TRANSLATE.md) | Local translation models and setup |
| [LoRA Training](LORA_TRAIN.md) | Fine-tuning image LoRAs locally |
| [llama-swap Integration](LLAMA_SWAP.md) | Using Icarus behind `llama-swap` |

## Technical Reference & Developers

| Guide | What's inside |
| --- | --- |
| [Full Technical Reference](DETAILS.md) | Every CLI option, environment variable, API endpoint, and engine detail |
| [Building by Hand](BUILD.md) | Manual CMake builds, packaging (`.deb`, `.rpm`, `.tar.zst`, Windows `.7z`), and tests |
| [Developer Tools](DEVTOOLS.md) | Compiler builds (`intel/llvm`), cross-compilation, and lints |
| [Benchmarking](BENCH.md) | Running `icarus --bench` and reading results |
| [Diagnostics (for AI Agents)](DIAGNOSE.md) | Structured diagnostic playbook and bug report format |
| [Intel Xe Notes](XE.md) | How the SYCL/Xe backend works and how it is verified |
| [KVA Approximate Prefill](KVA.md) | Experimental opt-in for faster long-prompt prefill (`XESTRATA_KVA=1`) |
| [Contributing](../CONTRIBUTING.md) | Rules, licensing, and how to submit PRs or bug reports |
