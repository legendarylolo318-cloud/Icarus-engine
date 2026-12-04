#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""A tiny terminal chat for a running Strata server (start it with run-<model>.sh first).

    python chat.py [--port 8095] [--think none|low|medium|high]
    python chat.py --swarm 3 "a task"              # three agents split the task, the lead merges their answers
    python chat.py --task "one task" --task "another"   # an agent each, at the same time

Type a message and press Enter.  /image <path> attaches a picture to your next message (when the server was set up
with images), /think <none|low|medium|high> sets how long the model thinks first, /swarm N <task> splits a task among
N agents, /swarm <task> | <task> | ... gives each agent its own (serve/swarm.py), /reset starts a new conversation,
/quit leaves.  The agents run at once in the server's parallel slots (setup's --parallel).  Standard library only.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
import urllib.request

from serve import swarm as swarm_mod


def stream(url, messages, think, max_tokens):
    body = {"model": "xestrata", "messages": messages, "stream": True, "max_tokens": max_tokens,
            "reasoning_effort": think}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])["choices"][0]["delta"]
            yield d.get("reasoning_content") or "", d.get("content") or ""


def run_swarm(base: str, think: str, max_tokens: int, task: str, agents: int, tasks: list, merge, color) -> int:
    """One swarm, its progress and answers on this terminal."""
    gray, reset = color

    def event(kind, d):
        if kind == "plan":
            if d["slots"] and d["slots"] < len(d["parts"]):
                print(f"{gray}(the server runs {d['slots']} request(s) at once: the other agents wait their turn; "
                      f"setup's --parallel sets more){reset}")
            if d["split"]:
                print(f"{gray}the lead split the task into {len(d['parts'])} parts{reset}")
        elif kind == "agent_start":
            print(f"{gray}[agent {d['agent']}] {d['task'][:200]}{reset}", flush=True)
        elif kind == "agent_done":
            how = (f"error: {d['error']}" if d.get("error") else
                   f"{d['tokens']} tokens in {d['seconds']} s" + (f", {d['tok_s']} tokens/s" if d['tok_s'] else ""))
            print(f"\n=== agent {d['agent']} ({how}) ===\n{d['text']}", flush=True)
        elif kind == "merge_start":
            print("\n=== the lead's answer ===")
        elif kind == "merge_delta":
            print(d["text"], end="", flush=True)
        elif kind == "done":
            print(f"\n{gray}[swarm: {len(d['results'])} agents, {d['tokens']} tokens in {d['agents_seconds']} s "
                  f"together, {d['tok_s']} tokens/s; {d['seconds']} s in all]{reset}")
    try:
        swarm_mod.Swarm(base, think=think, max_tokens=max_tokens, on_event=event).run(task, agents, tasks, merge)
    except swarm_mod.SwarmError as e:
        print(f"(swarm: {e})")
        return 1
    except KeyboardInterrupt:
        print("\n(swarm stopped)")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--think", default="medium", choices=["none", "low", "medium", "high"],
                    help="how long the model thinks before answering (none = answer directly)")
    ap.add_argument("--no-think", action="store_true", help="same as --think none")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--swarm", type=int, metavar="N", help="split TASK among N agents and merge their answers, then "
                    f"leave (2..{swarm_mod.MAX_AGENTS})")
    ap.add_argument("--task", action="append", default=[], metavar="TEXT",
                    help="a task for one agent of a swarm (give it once per agent), then leave")
    ap.add_argument("--merge", action=argparse.BooleanOptionalAction, default=None,
                    help="the lead merges the agents' answers into one (default: with --swarm, not with --task)")
    ap.add_argument("text", nargs="*", help="--swarm's task")
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    url = base + "/v1/chat/completions"
    gray, reset = ("\033[90m", "\033[0m") if sys.stdout.isatty() else ("", "")
    if a.swarm is not None or a.task:
        think = "none" if a.no_think else a.think
        return run_swarm(base, think, a.max_tokens, " ".join(a.text), a.swarm or 0, a.task, a.merge, (gray, reset))
    if a.text:
        ap.error("a task on the command line goes with --swarm N")
    messages: list = []
    pending: list = []
    think = "none" if a.no_think else a.think
    print(f"Icarus chat ({url}).  /image <path> = attach a picture, /think none|low|medium|high (now: {think}), "
          f"/swarm N <task> = N agents at once, /reset = new conversation, /quit = leave.")
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if user in ("/quit", "/exit"):
            return 0
        if user == "/reset":
            messages, pending = [], []
            print("(new conversation)")
            continue
        if user.startswith("/think"):
            level = user[6:].strip().lower()
            if level in ("none", "low", "medium", "high"):
                think = level
                print(f"(thinking: {think})")
            else:
                print("(usage: /think none|low|medium|high)")
            continue
        if user.startswith("/swarm"):
            rest = user[6:].strip()
            m = re.match(r"(\d+)\s+(.+)", rest, re.S)
            if m:
                run_swarm(base, think, a.max_tokens, m.group(2), int(m.group(1)), [], None, (gray, reset))
            elif "|" in rest:
                run_swarm(base, think, a.max_tokens, "", 0, [t for t in rest.split("|") if t.strip()], None,
                          (gray, reset))
            else:
                print("(usage: /swarm N <task> - N agents split it; /swarm <task> | <task> | ... - an agent each)")
            continue
        if user.startswith("/image"):
            path = user[6:].strip().strip('"').strip("'")
            if not os.path.isfile(path):
                print(f"(no such file: {path or '?'} - usage: /image <path to a picture>)")
                continue
            mime = mimetypes.guess_type(path)[0] or "image/jpeg"
            data = base64.b64encode(open(path, "rb").read()).decode()
            pending.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
            print(f"(picture attached: {os.path.basename(path)} - now type your question)")
            continue
        if not user:
            continue
        if pending:
            messages.append({"role": "user", "content": [*pending, {"type": "text", "text": user}]})
            pending = []
        else:
            messages.append({"role": "user", "content": user})
        answer, n, t0 = [], 0, time.time()
        print("model> ", end="", flush=True)
        try:
            in_think = False
            for reasoning, content in stream(url, messages, think, a.max_tokens):
                if reasoning:
                    if not in_think:
                        print(gray, end="")
                        in_think = True
                    print(reasoning, end="", flush=True)
                if content:
                    if in_think:
                        print(reset + "\n", end="")
                        in_think = False
                    print(content, end="", flush=True)
                    answer.append(content)
                n += 1
            if in_think:
                print(reset, end="")
        except OSError as e:
            print(f"\n(could not reach the server at {url}: {e})")
            messages.pop()
            continue
        dt = time.time() - t0
        print(f"\n{gray}[{n} chunks in {dt:.1f} s]{reset}")
        messages.append({"role": "assistant", "content": "".join(answer)})


if __name__ == "__main__":
    sys.exit(main())
