# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/swarm.py against a fake /v1/chat/completions (no engine, no GPU): the lead's split, the agents at the same
time, the merge, and the given tasks without one.

    python -m unittest serve.test_swarm -v
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import swarm  # noqa: E402


class Fake(BaseHTTPRequestHandler):
    """Streams a reply a word at a time: the plan as JSON for a request with a schema, else the prompt's last line
    back.  Counts the requests running at once."""
    running = 0
    most = 0
    bodies: list = []
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"concurrency": {"serving": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with Fake.lock:
            Fake.bodies.append(req)
            Fake.running += 1
            Fake.most = max(Fake.most, Fake.running)
        try:
            if req.get("response_format"):
                n = req["response_format"]["json_schema"]["schema"]["properties"]["parts"]["minItems"]
                text = json.dumps({"parts": [f"part {i + 1}" for i in range(n)]})
                words = [text]
            else:
                words = ("did " + req["messages"][-1]["content"].splitlines()[-1]).split(" ")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i, w in enumerate(words):
                time.sleep(0.05)
                d = {"choices": [{"delta": {"content": w if i == 0 else " " + w}}]}
                self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': len(words)}})}\n\n"
                             .encode())
            self.wfile.write(b"data: [DONE]\n\n")
        finally:
            with Fake.lock:
                Fake.running -= 1


class SwarmTest(unittest.TestCase):
    def setUp(self):
        Fake.running = Fake.most = 0
        Fake.bodies = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.events: list = []

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def sw(self):
        return swarm.Swarm(self.base, on_event=lambda k, d: self.events.append(k))

    def test_a_task_split_worked_at_once_and_merged(self):
        out = self.sw().run("write a story", agents=3)
        self.assertEqual(["part 1", "part 2", "part 3"], out["parts"])
        self.assertEqual(["did part 1", "did part 2", "did part 3"], [r["text"] for r in out["results"]])
        self.assertEqual(3, Fake.most)                       # the agents ran together
        systems = sorted(b["messages"][0]["content"] for b in Fake.bodies[1:4])
        self.assertTrue(all(f"agent {i} of 3" in s for i, s in zip((1, 2, 3), systems)))
        self.assertTrue(out["final"]["text"].startswith("did "))
        self.assertEqual(5, len(Fake.bodies))                # plan, three agents, merge
        self.assertEqual(2, out["slots"])
        self.assertEqual(["plan", "agent_start", "agent_done", "merge_start", "done"],
                         [k for i, k in enumerate(self.events) if k not in self.events[:i] and k != "agent_delta"
                          and k != "merge_delta"])

    def test_given_tasks_one_an_agent_without_a_merge(self):
        out = self.sw().run(tasks=["sum 1 and 2", "name a colour"])
        self.assertEqual(["did sum 1 and 2", "did name a colour"], [r["text"] for r in out["results"]])
        self.assertIsNone(out["final"])
        self.assertEqual(2, len(Fake.bodies))                # no plan, no merge
        self.assertEqual([[{"role": "user", "content": "sum 1 and 2"}], [{"role": "user", "content": "name a colour"}]],
                         sorted((b["messages"] for b in Fake.bodies), key=str, reverse=True))
        self.assertGreater(out["results"][0]["tokens"], 0)

    def test_limits(self):
        for kw in ({"task": "x", "agents": 1}, {"task": "x", "agents": swarm.MAX_AGENTS + 1}, {"agents": 2}):
            with self.assertRaises(swarm.SwarmError):
                self.sw().run(**kw)

    def test_the_plan_read_from_lines_and_extra_parts_joined(self):
        self.assertEqual(["a", "b"], swarm.split_parts("Here:\n1. a\n2. b", 2))
        self.assertEqual(["a", "b\n\nc"], swarm.split_parts('```json\n{"parts": ["a", "b", "c"]}\n```', 2))
        with self.assertRaises(swarm.SwarmError):
            swarm.split_parts("just one", 2)

    def test_a_server_that_is_not_there(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        with self.assertRaises(swarm.SwarmError):
            self.sw().run("x", agents=2)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)   # for tearDown's shutdown
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


if __name__ == "__main__":
    unittest.main()
