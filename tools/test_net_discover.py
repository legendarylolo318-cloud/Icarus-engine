# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/net_discover.py and the UDP half of net_pairs.discover: the hello, the responder and the merge.
Every socket is on 127.0.0.1 with an ephemeral port, the broadcast targets are passed explicitly, and the
systemctl-backed pieces (this_info, look_for_helpers) are only read or mocked - no real scan, no real LAN."""
import json
import socket
import time
import unittest
from unittest import mock

from serve import net_discover, net_helper, net_pairs

INFO = {"q": "icarus-hello", "address": "10.9.8.7", "name": "testpc", "version": "0.0.0-test",
        "role": "helper", "paired": True, "helper_port": 5555}


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ResponderTest(unittest.TestCase):
    def setUp(self):
        net_discover._responder = None          # start() is idempotent on the module global: reset per test

    def tearDown(self):
        sock = net_discover._responder
        net_discover._responder = None
        if sock is not None:
            sock.close()                        # the responder thread sees the closed socket and returns

    def ask(self, payload, timeout=2.0):
        port = net_discover._responder.getsockname()[1]
        c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        c.settimeout(timeout)
        try:
            c.sendto(payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8"),
                     ("127.0.0.1", port))
            data, _ = c.recvfrom(4096)
            return json.loads(data.decode("utf-8"))
        finally:
            c.close()

    def test_answers_a_hello(self):
        net_discover.start(port=0, info_fn=lambda: dict(INFO))
        d = self.ask({"q": "icarus-hello"})
        self.assertEqual(d["q"], "icarus-hello")
        self.assertEqual(d["address"], "10.9.8.7")
        self.assertEqual(d["helper_port"], 5555)
        self.assertEqual(d["role"], "helper")

    def test_ignores_other_questions_and_garbage_then_survives(self):
        net_discover.start(port=0, info_fn=lambda: dict(INFO))
        port = net_discover._responder.getsockname()[1]
        c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        c.settimeout(0.4)
        try:
            c.sendto(json.dumps({"q": "something-else"}).encode(), ("127.0.0.1", port))
            c.sendto(b"\xff\xfe not json", ("127.0.0.1", port))
            with self.assertRaises(socket.timeout):
                c.recvfrom(4096)
        finally:
            c.close()
        d = self.ask({"q": "icarus-hello"})     # the responder is still there for a real hello
        self.assertEqual(d["address"], "10.9.8.7")

    def test_this_info_has_every_announced_field(self):
        info = net_discover.this_info()         # reads this PC's settings and helper service; writes nothing
        for key in ("q", "address", "name", "version", "role", "paired", "helper_port"):
            self.assertIn(key, info)
        self.assertIn(info["role"], ("main", "helper"))
        self.assertIsInstance(info["paired"], bool)
        self.assertGreaterEqual(info["helper_port"], 0)

    def test_broadcast_collects_answers_and_dedupes_by_address(self):
        net_discover.start(port=0, info_fn=lambda: dict(INFO))
        port = net_discover._responder.getsockname()[1]
        answers = net_discover.broadcast(timeout=1.5, targets=[("127.0.0.1", port), ("127.0.0.1", port)])
        self.assertEqual(len(answers), 1)
        self.assertEqual(answers[0]["address"], "10.9.8.7")

    def test_broadcast_is_silent_when_nobody_answers(self):
        self.assertEqual(net_discover.broadcast(timeout=0.6, targets=[("127.0.0.1", free_port())]), [])


class DiscoverMergeTest(unittest.TestCase):
    def setUp(self):
        self._cache = net_pairs._scan_cache

    def tearDown(self):
        net_pairs._scan_cache = self._cache

    def test_udp_answers_and_the_scan_merge_without_duplicates(self):
        with mock.patch.object(net_discover, "broadcast", return_value=[
                {"address": "192.168.1.174", "helper_port": 5555},   # a helper: a candidate
                {"address": "192.168.1.101", "helper_port": 0},      # no helper service: not a candidate
                {"address": "", "helper_port": 5555},                # no address: not a candidate
                ]), mock.patch.object(net_helper, "look_for_helpers", return_value=["192.168.1.174", "192.168.5.5"]):
            code, obj = net_pairs.discover(force=True)
        self.assertEqual(code, 200)
        self.assertFalse(obj["cached"])
        self.assertEqual(obj["candidates"], ["192.168.1.174:5555", "192.168.5.5:5555"])

    def test_a_dead_broadcast_falls_back_to_the_scan(self):
        with mock.patch.object(net_discover, "broadcast", side_effect=OSError("no route")), \
                mock.patch.object(net_helper, "look_for_helpers", return_value=["192.168.1.174"]):
            code, obj = net_pairs.discover(force=True)
        self.assertEqual(obj["candidates"], ["192.168.1.174:5555"])

    def test_a_fresh_cache_answers_without_touching_the_lan(self):
        net_pairs._scan_cache = (time.time(), ["1.2.3.4:5555"])
        with mock.patch.object(net_discover, "broadcast") as b, \
                mock.patch.object(net_helper, "look_for_helpers") as look:
            code, obj = net_pairs.discover()
        self.assertTrue(obj["cached"])
        self.assertEqual(obj["candidates"], ["1.2.3.4:5555"])
        b.assert_not_called()
        look.assert_not_called()


if __name__ == "__main__":
    unittest.main()
