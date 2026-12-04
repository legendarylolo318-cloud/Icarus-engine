<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# A swarm: several agents of one model at once

A swarm runs several agents of the model Icarus serves at the same time, each on its own task. The model is loaded
once: the agents are requests that the engine decodes together in its batch slots ([BATCHING](BATCHING.md)).

## Turn on the slots

The agents run at once only when the server has that many slots. Set them once, for example two:

```bash
icarus change --parallel 2
```

With fewer slots than agents, the other agents wait their turn.
Each slot takes VRAM from the expert cache, so one request alone gets a little slower.

## Use it

| To | Run |
| --- | --- |
| Split one task among N agents; the lead merges their answers | `icarus chat --swarm N "the task"` |
| Give each agent its own task, side by side | `icarus chat --task "first task" --task "second task"` |
| The same inside the chat | `/swarm N the task`, or `/swarm first task \| second task` |

- **Split:** the lead agent splits the task into N parts that can be done alone. The agents each work one part at the
  same time, told what the whole task is. Then the lead puts their answers together into one. `--no-merge` keeps the
  answers apart.
- **Own tasks:** each agent gets only its task. The answers come back one by one, without a merge (`--merge` asks for
  one).
- `--think none|low|medium|high` and `--max-tokens` apply to every agent; the merge may write up to `--max-tokens`
  times the agents.
- On Windows the command is `icarus-cli chat --swarm N "the task"`.

## The API

`POST /v1/swarm` on the server does the same for apps:

```json
{"task": "the task", "agents": 3, "reasoning_effort": "low", "max_tokens": 2048, "stream": true}
{"tasks": ["first task", "second task"], "merge": false}
```

- The answer is JSON: `parts`, `results` (each agent's `task`, `text`, `tokens`, `seconds`, `tok_s`), `final` (the
  lead's merged answer, or null), `tokens`, `tok_s` (all agents' tokens over the time they ran) and `slots`.
- With `"stream": true` it is a stream of events, `data: {"type": ...}`: `plan`, `agent_start`, `agent_delta`,
  `agent_done`, `merge_start`, `merge_delta`, `done` (or `error`), then `data: [DONE]`.
- It takes the server's key like `/v1/chat/completions`. The agents are requests to the server's own
  `/v1/chat/completions`, so they show in the Monitor and in the request history.

## Speed

Qwen4-35B-A3B on a Radeon RX 9070 XT 16 GB with 31 GB of RAM (no helper PC), MTP drafting, two slots, warm,
600-token answers. "Each" is one agent's own speed, "together" both agents' tokens over the time they ran.

| Size | One request alone | Two agents: each | Two agents: together |
| --- | ---: | ---: | ---: |
| UD-Q3_K_XL | 81 to 88 tokens/s | 59 to 63 tokens/s | 118 to 120 tokens/s |
| UD-Q4_K_XL | 78 to 79 tokens/s | 50 to 52 tokens/s | 92 to 101 tokens/s |
