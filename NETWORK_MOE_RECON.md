# Network MoE recon: splitting XeStrata's experts across LAN machines

Research only; no source changed. Read from the tree at clone time (2026-11-30). Line numbers drift; names are stable.
Model in mind: Qwen3.8-Flash-Next (48 MoE layers x 512 experts = 24,576; top-10 routed; `n_embd` 2560, expert FF 640,
Q2_0 blob 1,382,400 B: `include/strata/kernels/cpu/expert.hpp`). Other MoEs run on `PlainModel` and share the same seam.

## 1. Where expert placement and caching live

| Tier | Where | Key names |
| --- | --- | --- |
| GPU hot set (VRAM slots) | `include/strata/core/expert_cache.hpp`, `src/core/expert_cache.cpp` | `ExpertCache::open / open_sized / slot_of / grow / shrink`; residency table `host_res[layer*n_expert+e] = slot or -1` |
| What goes in it | `include/strata/core/expert_tier.hpp` | `plan_profile_fill` (from `--expert-profile`), adaptive `choose_swaps`, `choose_ram_swaps`, `resident_stage_swaps`, `adapt_swap_budget`; swap execution in `generate.cpp` (`--adapt-every`, `--adapt-async`) and `plain_model.cpp` |
| RAM tier | `include/strata/core/expert_source.hpp`, `src/core/expert_source.cpp` | `ExpertSource` (:173) base; `ArenaExpertSource` (:1099) all experts in one mlock'd mapping |
| Disk / low-RAM tier | same files | `FileExpertSource` (:651): GGUF / `experts.bin` read in place (`--mmap-experts`, `--low-ram`); `RouterLookahead` (:275) predicts layer+1..+4 from the current input and prefetches |
| Second-GPU tier | `include/strata/core/remote_experts.hpp`, `src/core/remote_experts.cpp` | `RemoteExperts` (static profile-filled cache on another GPU), `remote_ranking`, `remote_placement` (`stripe` / `layer`) |
| Placement policy | `generate.cpp` (Qwen3.8 engine), `plain_model.cpp` ~2609-2667 (plain engine), `split_role.cpp`, `split_predict.cpp` | `--expert-cache-device1..3`, `--expert-cache-remote-placement`, `--layer-split auto` cost model |

Two engines must both get any change (AGENTS.md "Two engines, one set of capabilities"): `src/program/generate.cpp` and
`src/program/plain_generate.cpp` + `src/core/plain_model.cpp`. The window protocol below is the shared part.

## 2. The seam: where CPU-fallback expert compute is dispatched

Per MoE layer, per decode/verify window, the GPU graph rings a doorbell and the host answers it:

1. `MoeWindow::answer` (`src/core/moe_window.cpp:965`) calls a `MoePoolFn`
   (`moe_window.hpp:46`): `pool(user, x_f, ids, n_tok, k, out, tb, layer)`.
   `x_f` = normed input (n_tok x 2560 fp32, host-mapped), `ids` = n_tok x 10 routed experts,
   `out` = n_tok*k x 2560 fp32, **unweighted per-expert rows in routing order**, GPU-served rows zeroed. The GPU combines.
2. Implementations: `drive_pool_multi` (`generate.cpp:998`), `drive_pool_split` (:1039, layer split), `PlainModel::pool_fn`
   (`plain_model.cpp:4027`). All end in **`expert_pool_dispatch_multi`** (`src/core/expert_source.cpp:3320`).
3. That function classifies every (token, expert) entry into `kind[]`: `-1` CPU, `0` VRAM hit, `1` PCIe share,
   `2` helper GPU, `-2` skipped (route-tail skip), and publishes the GPU's plan through `GpuPlanSink` (`expert_source.hpp:316`)
   *before* the CPU starts, so GPU and CPU overlap.
4. CPU rows run in `d.pool->run_split_multi_native(...)` / `run_split_multi` (~`expert_source.cpp:3700`;
   `ExpertPool` in `src/kernels/cpu/pool.cpp`, kernels `expert.cpp`, `native_expert.cpp`).

**Natural insertion point: the existing helper-GPU hook.** `d.remote[r]->begin(layer, x, ids, n_tok, k, kind, host_res, err)`
is called after classification (`expert_source.cpp` ~3545), marks the rows it claims (`owns(i)` -> `kind = 2`), then
`d.remote[r]->finish(out, err)` joins and writes rows into `out` (lines ~2913 and ~3705). A `NetExperts` class with the same
`begin / owns / holds / finish` shape (begin = serialize + send asynchronously, finish = wait + scatter rows into `out`)
slots in with `remote_count`/`remote[3]` generalized, no change to the GPU graph or `MoeWindow`. `holds()` feeds the plan so
claimed experts are not also fetched over PCIe. `RemoteExperts` already solves the hard parts: claiming rows, `kind`
bookkeeping, per-window timing (`ms_begin`, `ms_wait`), spin-then-block waiting, and `layer`-wise placement meant for a shared slow link (USB4).

Not the seam: `FileExpertSource` / `ExpertSource` is weights-to-compute (bytes of a blob). Fetching blobs over the network is
the wrong direction (see section 3). One legitimate use: `RemoteExperts::copy_cached_blobs` (`STRATA_PREFILL_HELPER_SOURCE`)
is the pattern for a remote blob source for prefill.

## 3. Per-token network traffic and latency budget

Constants: H = 2560, k = 10, 48 MoE layers, window T <= 16 (`kWindowMaxT`), T ~ 1-4 typical with MTP.

| Item | Size |
| --- | --- |
| Input row, fp32 / fp16 / Q8_1 (experts already take Q8_1) | 10,240 / 5,120 / 2,880 B |
| ids + weights per token | 80 B |
| Output, per-expert rows as now (10 x fp32) | 102,400 B |
| Output, remote sums its share with the router weights (needs weights sent; combine changes) fp32 / fp16 | 10,240 / 5,120 B |
| One layer, one token, summed-fp16 return | ~8 KB (Q8 in) to ~10 KB (fp16 in) |
| One token, all 48 layers, per node | ~0.4-0.5 MB |
| Expert weights per layer-token, if streamed (10 x 1.38 MB) | 13.8 MB: **never stream weights**; placement must be static |

Bytes scale linearly with T; **round trips do not**: layer l+1's routing depends on layer l's output, so a window costs
**48 serial round trips** (layers are sequential), amortized over T tokens only by speculation.

Wire time per direction (usable ~117 MB/s on 1GbE, ~290 MB/s on 2.5GbE):

| Per layer, T = 1, 10 KB each way | 1 GbE (laptop) | 2.5 GbE (desktop) |
| --- | --- | --- |
| serialization | ~85 us x 2 | ~35 us x 2 |
| + LAN RTT (wired, kernel TCP, busy-poll) | ~0.1-0.25 ms | ~0.1-0.2 ms |
| per layer | ~0.3-0.4 ms | ~0.2-0.3 ms |
| x 48 layers, per window | **~15-20 ms** | **~10-15 ms** |
| T = 4, Q8 in + fp16 summed out (~31 KB) | ~0.4 ms/layer, ~20 ms/window | ~0.25 ms/layer, ~12 ms/window |

The laptop link is the bottleneck of any desktop-laptop pair (1GbE). Rough comparison: decode is tens of tok/s, i.e. 10-40 ms
a token, so a *synchronous* per-layer RPC roughly doubles layer time unless it overlaps local work (it can: issue
`begin()` at the doorbell, as the CPU pool does, and `finish()` after the local share). Wi-Fi (3-10 ms RTT -> 150-500 ms/window)
is unusable for per-layer RPC; the iPhone/iPad stage will need layer-pipeline placement (section 5) or only cold/prefix experts. These
are estimates, not measurements (`unverified`); measure RTT with `src/core/link_probe.cpp`-style probing before designing.

Other levers already in the code: route-tail skip (`-2`, ranks 7-9 dropped, `DETAILS.md` ~l.134-175) cuts per-layer remote
experts; `XESTRATA_ROUTE_PRIOR` swaps missed experts for resident ones (changes outputs, off by default); `RouterLookahead` could
pre-send `x` to the owner of layer+1/+2 experts (partially hides RTT, loses precision the further it looks).

Low-RAM note: the laptop's 16 GB cannot hold the 34 GB expert set; a remote node holding the cold set is exactly the case where
network experts beat `FileExpertSource` reading from SSD (SSD miss = 1.38 MB read; remote miss = 10 KB round trip, but ~0.3 ms latency vs ~50-200 us NVMe).

## 4. MTP / speculative helper interaction

- The MTP draft layer (`src/core/mtp.cpp`, `MtpDrafter`) owns its 512 experts **fully in VRAM** on the last stage
  (`experts_`, `share_experts`); it never touches the pool, so drafting stays local and costs no network.
- Verification is the expensive part: one pass of all 48 layers over 1 + up-to-3 MTP drafts (prompt-lookup: up to 5), i.e. one
  `answer()` per layer with `n_tok = T`. T rows share one request per layer, so **speculation is the main way to amortize the
  48 round trips**: an accepted-length of 2.1-3.4 (DETAILS.md "How it works") cuts per-token network cost by the same factor.
- Cost side: a larger T unions more distinct experts per layer, so more remote experts per call and more bytes; draft acceptance
  falls if the remote path ever returns approximations (route prior / tail skip), so keep remote results exact.
- The adaptive tier's routing counts (`usage`, `route_rec`) are produced inside `expert_pool_dispatch_multi`; a remote node
  has no residency feedback unless counts flow back (the master keeps the tier decisions; the node only executes).
- `--pipeline-windows 2` / `--batch-groups` already run two windows in flight over stages; a network stage wants this on
  (hide RTT under the other window's compute).

## 5. Multi-GPU layer split (MULTIGPU.md): reusable for remote nodes?

How it works: `--layer-split K` gives each GPU a contiguous layer range with its own dense weights, sessions (GDN state, QSA
KV) and expert cache. Stages hand off **once per verify window per boundary** through host memory:
`Verifier::handoff_floats = hc*n_embd + n_embd + hc = 4*2560 + 2560 + 4 = 12,804 floats = 51 KB/token` (fp32). A stage only
talks to the next one through `StageLink` (`include/strata/core/verify.hpp:~66`; `InProcessStage` at :113 is the sole
implementation). The header says explicitly that "another process, another machine" can stand behind that interface.
`--layer-split auto` (`split_predict.cpp`, `split_role.cpp`) already prices hand-offs from link speed (`link_probe.cpp`)
and chooses split vs helper vs single GPU.

Verdict:
- **Layer split over the network is the more reusable shape, and cheaper**: 1 crossing per boundary per window
  (T=4: ~205 KB, ~1.8 ms on 1GbE) versus 48 crossings per window for per-layer expert RPC. It suits the iPhone/iPad later too
  (give them a few layers). Cost: each node needs its dense weights, KV/GDN state and expert cache for its layers.
- Blockers, all marked in code as "LAYER SPLIT, same process only": one shared CPU pool, one RAM expert region, one residency table
  (`Drive::host_res`), one adaptive tier, host-side driving of each stage's verifier/session (`SplitDrive`, `GpuStage` in
  `generate.cpp`), "same process" pointer arguments in `StageLink` (`set_history`, `read_logits`...), conversation parking that
  copies every stage's session. `MULTIGPU.md` "Limits": "One PC only: no GPUs over the network"; also a split across 3+ GPUs
  and two Radeons are unverified.
- Helper-expert mode (`RemoteExperts`, `--expert-cache-device1..3`) is the closer *data-shape* match to remote experts: GPU 0
  keeps all dense work, helpers hold static expert caches, per-layer round trip of x and result rows; `layer` placement keeps one
  layer on one helper to cut switches over a shared link.

Suggested order for the future project (opinion): (1) wire `StageLink` over TCP/RDMA-less sockets for a 2-node layer split
(desktop front, laptop back), measure; (2) add a `NetExperts` modeled on `RemoteExperts` for laptop-held cold experts; (3) phones/tablets
as small layer stages or opportunistic expert hosts, only after the LAN numbers are real.

## 6. Status: the first working piece (2026-12-01)

Built and tested on the desktop (free mode, loopback only; not yet over the LAN, not yet in either engine):

- `include/strata/platform/tcp.hpp`, `src/platform/tcp.cpp`: a blocking TCP socket (POSIX, and a Winsock branch that is `unverified`: not compiled).
- `include/strata/core/net_experts.hpp`, `src/core/net_experts.cpp`: the wire protocol (16-byte header, Hello / Request / Result / Error, little-endian,
  window numbers), `net::Worker` (holds a static expert set, computes with `ExpertPool::run_split_multi_native`, returns the
  weighted per-token sum as FP32 or FP16) and `net::Client` (`begin` / `finish`, the `RemoteExperts` shape).
- `net_experts_test` (CTest): worker and client in one process; FP32 replies are bit for bit the local pool's.
- `xestrata-net-bench`: `server`, `client HOST` and `loopback` modes with synthetic experts, for the two-machine latency and compute numbers.

Not done: hooking `Client` into `expert_pool_dispatch_multi` (both engines), the host-side combine of the partial rows, a worker
that reads real GGUF experts, placement (which experts go to the worker), prefill, reconnects.
