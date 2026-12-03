# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""This PC's other GPUs as helpers (serve/local_helpers.py), with a stand-in for the worker."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import local_helpers as lh

WORKER = """#!{py}
import socket, sys, time
if "bad" in sys.argv[0]: sys.exit(1)
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1]))); s.listen()
while True: s.accept()[0].close()
"""


@unittest.skipIf(os.name == "nt", "the stand-in is a script")
class Helpers(unittest.TestCase):
    def make(self, cards, text=WORKER):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        exe = Path(d.name, "icarus-net-worker")
        exe.write_text(text.format(py=sys.executable))
        exe.chmod(0o755)
        self.said: list[str] = []
        with mock.patch.object(lh.gpu_select, "scope", side_effect=lambda e, env, pci: dict(os.environ)), \
                mock.patch.object(lh.idle_watch.watch, "add"):
            h = lh.LocalHelpers(str(Path(d.name, "icarus-engine")), {}, cards, say=lambda t, **k: self.said.append(t))
        self.addCleanup(h.close)
        return h

    def test_one_for_each_card(self):
        h = self.make(["0000:05:00.0", "0000:06:00.0", "0000:05:00.0"])
        self.assertEqual(2, len(h.addresses))
        self.assertEqual(2, len(set(h.addresses)))
        h.running[0]["proc"].kill()
        h.running[0]["proc"].wait()
        h._check()                                                       # started again at the same port
        deadline = time.monotonic() + 10
        while not lh.answers(h.running[0]["port"]) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(lh.answers(h.running[0]["port"]))
        h.close()
        self.assertTrue(all(x["proc"].poll() is not None for x in h.running))
        h._check()
        self.assertTrue(all(x["proc"].poll() is not None for x in h.running))

    def test_a_worker_that_does_not_start_is_left_out(self):
        h = self.make(["0000:05:00.0"], "#!{py}\nimport sys\nsys.exit(1)\n")
        self.assertEqual([], h.addresses)
        self.assertIn("did not start", self.said[0])

    def test_the_engines_arguments(self):
        self.assertEqual(["--x"], lh.with_addresses(["--x"], []))
        self.assertEqual(["--x", "--net-experts", "127.0.0.1:1"], lh.with_addresses(["--x"], ["127.0.0.1:1"]))
        self.assertEqual(["--net-experts", "127.0.0.1:1,pc:5555", "--y"],
                         lh.with_addresses(["--net-experts", "pc:5555", "--y"], ["127.0.0.1:1"]))
        a = lh.worker_args(Path("w"), 7)
        self.assertEqual("127.0.0.1", a[a.index("--bind") + 1])          # never on the network: it is not encrypted


if __name__ == "__main__":
    unittest.main()
