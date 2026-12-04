# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""A swarm: several agents of the one model the server runs, each on its own task, at the same time.

The model is loaded once: the agents are requests that decode together in the engine's batch slots (the config's
"parallel": N, setup's --parallel; with fewer slots than agents the rest wait their turn).  Two ways to use it:

- your own tasks, one an agent (`tasks`): each agent answers its task, and the answers come back side by side;
- one task and a number of agents (`task`, `agents`): a lead agent splits the task into that many parts, the agents
  work the parts at once, and the lead puts their answers together into one (`merge`, on by default here).

Used by chat.py (`icarus chat --swarm`, and /swarm in the chat) and by the server's POST /v1/swarm.  Standard library
only: it speaks the server's /v1/chat/completions like any client.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

MAX_AGENTS = 16                      # the engine's batch window takes at most 16 requests together (server.PARALLEL_MAX)
THINK = ("none", "low", "medium", "high")

PLAN_PROMPT = (
    "You lead a team of {n} agents who each work on one part of a task at the same time, without seeing each other's "
    "work.  Split the task below into exactly {n} parts that can be done independently, and write each part as a "
    "complete instruction its agent can follow alone (say what to produce, and give it any context from the task it "
    "needs).  Answer with JSON only: {{\"parts\": [\"...\", ...]}} with {n} strings.\n\nThe task:\n{task}")
AGENT_PROMPT = (
    "You are agent {i} of {n} in a team working on one larger task at the same time.  Do only your own part, "
    "completely; the others do theirs.\n\nThe whole task, for context:\n{task}")
MERGE_PROMPT = (
    "Your team of {n} agents worked on parts of the task below at the same time.  Their answers follow.  Put them "
    "together into one complete answer to the task: keep what is right, remove repetition, fix contradictions, and "
    "fill a gap between the parts if there is one.  Do not mention the agents.\n\nThe task:\n{task}\n\n{answers}")

Event = Callable[[str, dict], None]


class SwarmError(Exception):
    pass


def _post(url: str, body: dict, key: str, timeout: float):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read() or b"{}").get("error", {}).get("message") or e.reason
        except ValueError:
            msg = e.reason
        raise SwarmError(f"the server answered {e.code}: {msg}") from None
    except (urllib.error.URLError, OSError) as e:
        raise SwarmError(f"the server at {url} does not answer ({e})") from None


def split_parts(text: str, n: int) -> list[str]:
    """The planner's parts: its JSON {"parts": [...]} (or a bare list, or JSON inside a code fence), else its numbered
    or bulleted lines.  Exactly n parts: more are joined into the last, too few is an error."""
    parts: list = []
    m = re.search(r"[\[{].*[\]}]", text, re.S)
    if m:
        try:
            got = json.loads(m.group(0))
            parts = got.get("parts", []) if isinstance(got, dict) else got
        except ValueError:
            parts = []
    if not (isinstance(parts, list) and all(isinstance(p, str) for p in parts)) or not parts:
        parts = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+", "", ln).strip() for ln in text.splitlines()
                 if re.match(r"^\s*(?:\d+[.)]|[-*•])\s+\S", ln)]
    parts = [p.strip() for p in parts if p and p.strip()]
    if len(parts) < n:
        raise SwarmError(f"the lead agent split the task into {len(parts)} parts, not {n}")
    return parts[:n - 1] + ["\n\n".join(parts[n - 1:])]


class Swarm:
    """Agents of one server's model.  `base`: the server's address (http://127.0.0.1:8095); `on_event(kind, data)`
    hears the progress: "plan" {parts}, "agent_start" {agent, task}, "agent_delta" {agent, text, reasoning},
    "agent_done" {agent, ...result}, "merge_start" {}, "merge_delta" {text}, "done" {...}."""

    def __init__(self, base: str, key: str = "", model: str = "xestrata", think: str = "low", max_tokens: int = 4096,
                 timeout: float = 3600, on_event: Event | None = None):
        self.url = base.rstrip("/") + "/v1/chat/completions"
        self.base, self.key, self.model, self.think = base.rstrip("/"), key, model, think
        self.max_tokens, self.timeout = max_tokens, timeout
        self.on_event = on_event or (lambda kind, data: None)
        self.cancel = threading.Event()
        self._lock = threading.Lock()

    def _event(self, kind: str, data: dict) -> None:
        with self._lock:                 # one at a time: a terminal's lines or a stream's events do not interleave
            self.on_event(kind, data)

    def slots(self) -> int:
        """The requests the server decodes together (its /v1/status' concurrency); 0 when it does not say."""
        req = urllib.request.Request(self.base + "/v1/status",
                                     headers={"Authorization": f"Bearer {self.key}"} if self.key else {})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return int(json.loads(r.read()).get("concurrency", {}).get("serving") or 0)
        except (urllib.error.URLError, OSError, ValueError, TypeError, AttributeError):
            return 0

    def ask(self, messages: list, think: str, max_tokens: int, delta: Callable[[str, str], None] | None = None,
            schema: dict | None = None) -> dict:
        """One streamed request: {"text", "tokens", "seconds", "first_s", "tok_s"} (tok_s: the answer's tokens over
        the time from its first token to its last, the decode alone)."""
        body = {"model": self.model, "messages": messages, "stream": True, "max_tokens": max_tokens,
                "reasoning_effort": think, "stream_options": {"include_usage": True}}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "parts", "schema": schema}}
        t0 = time.monotonic()
        first = last = None
        text, tokens, chunks = [], 0, 0
        with _post(self.url, body, self.key, self.timeout) as r:
            for raw in r:
                if self.cancel.is_set():
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("error"):
                    raise SwarmError(str(d["error"].get("message") or d["error"]))
                if d.get("usage"):
                    tokens = int(d["usage"].get("completion_tokens") or 0)
                for c in d.get("choices") or []:
                    piece = c.get("delta") or {}
                    content, reasoning = piece.get("content") or "", piece.get("reasoning_content") or ""
                    if content or reasoning:
                        now = time.monotonic()
                        first = first if first is not None else now
                        last = now
                        chunks += 1
                        text.append(content)
                        if delta:
                            delta(content, reasoning)
        seconds = time.monotonic() - t0
        tokens = tokens or chunks
        span = (last - first) if first is not None and last is not None else 0.0
        return {"text": "".join(text).strip(), "tokens": tokens, "seconds": round(seconds, 2),
                "first_s": round(first - t0, 2) if first is not None else None,
                "tok_s": round((tokens - 1) / span, 1) if span > 0 and tokens > 1 else None}

    def plan(self, task: str, n: int) -> list[str]:
        schema = {"type": "object", "properties": {"parts": {"type": "array", "items": {"type": "string"},
                                                             "minItems": n, "maxItems": n}},
                  "required": ["parts"]}
        got = self.ask([{"role": "user", "content": PLAN_PROMPT.format(n=n, task=task)}], "none",
                       min(self.max_tokens, 2048), schema=schema)
        return split_parts(got["text"], n)

    def agent(self, i: int, n: int, own: str, whole: str | None) -> dict:
        """Agent i (from 1) on its own task: a part of `whole` (the split task, which it is told for context), or a
        task of its own (whole None)."""
        self._event("agent_start", {"agent": i, "task": own})
        messages = ([{"role": "system", "content": AGENT_PROMPT.format(i=i, n=n, task=whole)}]
                    if whole is not None else []) + [{"role": "user", "content": own}]
        try:
            got = self.ask(messages, self.think, self.max_tokens,
                           lambda c, r: self._event("agent_delta", {"agent": i, "text": c, "reasoning": r}))
        except SwarmError as e:
            got = {"text": "", "tokens": 0, "seconds": 0.0, "first_s": None, "tok_s": None, "error": str(e)}
        result = {"agent": i, "task": own, **got}
        self._event("agent_done", result)
        return result

    def run(self, task: str = "", agents: int = 0, tasks: list[str] | None = None, merge: bool | None = None) -> dict:
        """The swarm's work.  `tasks`: one an agent, as given; else `task` split among `agents` (2..MAX_AGENTS).
        `merge`: the lead's one answer from the agents' (default: on for a split task, off for given tasks), written in
        up to max_tokens times the agents.
        {"parts", "results", "final", "seconds", "tokens", "tok_s" (all agents' tokens over the wall time while
        they ran), "slots"}."""
        tasks = [t.strip() for t in (tasks or []) if t and t.strip()]
        if tasks:
            n, whole = len(tasks), task.strip() or "\n".join(f"- {t}" for t in tasks)
        else:
            n, whole = agents, task.strip()
            if not whole:
                raise SwarmError("give the swarm a task, or a task for each agent")
        if not 1 <= n <= MAX_AGENTS or (not tasks and n < 2):
            raise SwarmError(f"a swarm has 2 to {MAX_AGENTS} agents, not {n}")
        merge = (not tasks) if merge is None else merge
        t0 = time.monotonic()
        slots = self.slots()
        parts = tasks if tasks else self.plan(whole, n)
        self._event("plan", {"parts": parts, "slots": slots, "split": not tasks})
        t1 = time.monotonic()
        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(lambda ip: self.agent(ip[0] + 1, n, ip[1], None if tasks else whole),
                                    enumerate(parts)))
        work_s = time.monotonic() - t1
        tokens = sum(r["tokens"] for r in results)
        final = None
        if merge and not self.cancel.is_set():
            self._event("merge_start", {})
            answers = "\n\n".join(f"Agent {r['agent']} (its part: {r['task']}):\n{r['text'] or '(no answer)'}"
                                  for r in results)
            final = self.ask([{"role": "user", "content": MERGE_PROMPT.format(n=n, task=whole, answers=answers)}],
                             self.think, self.max_tokens * n,          # room for every part's answer
                             lambda c, r: self._event("merge_delta", {"text": c}))
        out = {"parts": parts, "results": results, "final": final, "slots": slots,
               "seconds": round(time.monotonic() - t0, 2), "agents_seconds": round(work_s, 2), "tokens": tokens,
               "tok_s": round(tokens / work_s, 1) if work_s > 0 else None}
        self._event("done", out)
        return out
