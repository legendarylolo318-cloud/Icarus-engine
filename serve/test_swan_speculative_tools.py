# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Speculative read-only tool execution in serve/server.py run_with_mcp:
1) Read-only calls overlap with remaining token streaming and with each other while committing in exact serial order.
2) Mutating calls never run speculatively and block subsequent read-only calls in the same reply.
3) Client-owned calls or non-stop finishes cancel and discard speculative calls cleanly.
"""
import threading
import time
import unittest

from serve import server as srv


class _Call:
    def __init__(self, cid: str, name: str, arguments: str):
        self.id = cid
        self.name = name
        self.arguments = arguments


class _FakeSvc:
    def __init__(self, rounds_script):
        self.rounds = list(rounds_script)
        self.idx = 0
        self.vision = None
        self.images = None
        self.request_trace = type("T", (), {"debug": None})()
        self.debug_log = None
        self.tokenizer = type("Tok", (), {"encode": lambda self, s: [1, 2, 3]})()
        self.template = type("Tpl", (), {"render": lambda self, *a, **kw: "prompt"})()

    def prepare(self, messages, tools, kw, max_req, cancel=None):
        return [1], False, 64

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None, declared_only=True):
        events, finish = self.rounds[self.idx]
        self.idx += 1
        for delay, ev in events:
            if delay:
                time.sleep(delay)
            yield "event", ev
        yield "done", {"completion_tokens": 10, "finish": finish}


class _FakeHub:
    def __init__(self, ro_names: set[str], tool_delay: float = 0.08):
        self.settings = {"max_rounds": 4}
        self._ro = set(ro_names)
        self.delay = tool_delay
        self.started: list[tuple[str, float]] = []
        self.cancelled_names: list[str] = []
        self._lock = threading.Lock()

    def routes(self):
        return {n: (None, n) for n in ("ro_a", "ro_b", "write_x", "ro_c")}

    def read_only_tools(self):
        return set(self._ro)

    def call(self, name, arguments, cancel=None):
        t0 = time.monotonic()
        with self._lock:
            self.started.append((name, t0))
        end = t0 + self.delay
        while time.monotonic() < end:
            if cancel is not None and cancel.is_set():
                with self._lock:
                    self.cancelled_names.append(name)
                raise srv.McpCancelled()
            time.sleep(0.005)
        txt = f"res:{name}"
        return {"ok": True, "text": txt, "chars": len(txt), "truncated": False, "ms": int(self.delay * 1000)}


class SwanSpeculativeToolsTest(unittest.TestCase):
    def test_parallel_readonly_overlaps_and_preserves_serial_order(self):
        # Two 100ms read-only tool calls with 60ms of streaming between/after them:
        # serial would take >= 320ms (120ms stream + 200ms tools); speculative overlaps to ~160ms.
        r1 = [
            (0.0, srv.Event("tool_start", call=_Call("c1", "ro_a", "{}"))),
            (0.0, srv.Event("tool_call", call=_Call("c1", "ro_a", "{}"))),
            (0.06, srv.Event("tool_start", call=_Call("c2", "ro_b", "{}"))),
            (0.0, srv.Event("tool_call", call=_Call("c2", "ro_b", "{}"))),
            (0.06, srv.Event("content", "done")),
        ]
        r2 = [(0.0, srv.Event("content", "final"))]
        svc = _FakeSvc([(r1, "stop"), (r2, "stop")])
        hub = _FakeHub({"ro_a", "ro_b"}, tool_delay=0.10)
        cancel = threading.Event()

        t0 = time.monotonic()
        out = list(srv.run_with_mcp(
            svc, hub, [{"role": "user", "content": "hi"}], [], {}, [1], False, 64, 128, {}, cancel,
            {"ro_a", "ro_b"},
        ))
        elapsed = time.monotonic() - t0

        results = [x for k, x in out if k == "mcp" and x.get("event") == "result"]
        self.assertEqual([r["id"] for r in results], ["c1", "c2"])
        self.assertEqual([r["text"] for r in results], ["res:ro_a", "res:ro_b"])
        # Significant wall-clock speedup (>30% faster than 320ms serial floor)
        self.assertLess(elapsed, 0.24, f"expected overlapped execution <0.24s, got {elapsed:.3f}s")

    def test_mutating_tool_blocks_subsequent_speculation(self):
        r1 = [
            (0.0, srv.Event("tool_call", call=_Call("c1", "write_x", "{}"))),
            (0.0, srv.Event("tool_call", call=_Call("c2", "ro_c", "{}"))),
            (0.05, srv.Event("content", "tail")),
        ]
        r2 = [(0.0, srv.Event("content", "final"))]
        svc = _FakeSvc([(r1, "stop"), (r2, "stop")])
        hub = _FakeHub({"ro_c"}, tool_delay=0.02)
        cancel = threading.Event()

        t_stream_end = []
        orig_run = svc.run

        def wrapped_run(*a, **kw):
            yield from orig_run(*a, **kw)
            t_stream_end.append(time.monotonic())

        svc.run = wrapped_run
        list(srv.run_with_mcp(
            svc, hub, [{"role": "user", "content": "hi"}], [], {}, [1], False, 64, 128, {}, cancel,
            {"write_x", "ro_c"},
        ))
        # Both write_x and ro_c must start ONLY after streaming ended
        self.assertEqual([n for n, _ in hub.started], ["write_x", "ro_c"])
        for name, ts in hub.started:
            self.assertGreaterEqual(ts, t_stream_end[0] - 0.002, f"{name} ran before stream end")

    def test_client_tool_cancels_and_discards_speculative_call(self):
        r1 = [
            (0.0, srv.Event("tool_call", call=_Call("c1", "ro_a", "{}"))),
            (0.03, srv.Event("tool_call", call=_Call("own1", "client_tool", "{}"))),
        ]
        svc = _FakeSvc([(r1, "stop")])
        hub = _FakeHub({"ro_a"}, tool_delay=0.20)
        cancel = threading.Event()

        out = list(srv.run_with_mcp(
            svc, hub, [{"role": "user", "content": "hi"}], [], {}, [1], False, 64, 128, {}, cancel,
            {"ro_a"},
        ))
        time.sleep(0.03)
        results = [x for k, x in out if k == "mcp" and x.get("event") == "result"]
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].get("skipped"))
        self.assertIn("ro_a", hub.cancelled_names)


if __name__ == "__main__":
    unittest.main()
