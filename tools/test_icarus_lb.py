#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Tests for tools/icarus_lb.py, all on 127.0.0.1 with ephemeral ports (never 8095/8096/8097/5555).

    python3 -m unittest tools.test_icarus_lb   (or: python3 tools/test_icarus_lb.py -v)

Covers: TCP forwarding both ways, least-connections spread across two backends, a dead backend skipped (and
reported ok=false by GET /status), POST /backends hot-swap and its 400 validation, and config persistence.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import icarus_lb as LB  # noqa: E402


def free_port() -> int:
    """A port nothing listens on: bind to 0, read it, close it (small race window, good enough here)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class EchoBackend:
    """A threading echo server on 127.0.0.1:<ephemeral>; with a banner it prefixes every accepted connection
    with 'backend <port>\\n' so a test can tell which backend a client landed on."""

    def __init__(self, banner: bool = False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.banner = f"backend {self.port}\n".encode() if banner else b""
        self._running = True
        self.thread = threading.Thread(target=self._serve, name=f"echo-{self.port}", daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        self.sock.settimeout(0.2)
        while self._running:
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(10)
            if self.banner:
                conn.sendall(self.banner)
            while data := conn.recv(65536):
                conn.sendall(data)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def stop(self) -> None:
        self._running = False
        self.thread.join(timeout=2)
        try:
            self.sock.close()
        except OSError:
            pass


def http_json(url: str, payload=None):
    """GET (payload None) or POST JSON; returns (status, parsed body), 4xx bodies included."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        with err:
            return err.code, json.loads(err.read())


def recv_line(sock: socket.socket) -> bytes:
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = sock.recv(1)
        if not chunk:
            raise AssertionError("connection closed before a full line arrived")
        buf += chunk
    return buf


def banner_port(line: bytes) -> int:
    return int(line.split()[1])


class LbTestBase(unittest.TestCase):
    """Runs one icarus_lb instance per test in a thread; everything ephemeral on 127.0.0.1."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="icarus_lb_test_")
        self.addCleanup(self._tmp.cleanup)
        self.config_path = os.path.join(self._tmp.name, "config.json")
        self.backends: list[EchoBackend] = []
        self.clients: list[socket.socket] = []
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.result: dict = {}
        self.thread: threading.Thread | None = None

    def tearDown(self) -> None:
        for sock in self.clients:            # close clients first: run() waits for its handlers to finish
            try:
                sock.close()
            except OSError:
                pass
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            self.assertFalse(self.thread.is_alive(), "icarus_lb.run did not stop")
        for backend in self.backends:
            backend.stop()

    def start_lb(self, backends: list[list], write_config: bool = True) -> dict:
        cfg = {"listen": {"host": "127.0.0.1", "port": 0},
               "backends": [list(b) for b in backends],
               "control": {"host": "127.0.0.1", "port": 0},
               "mode": "least-connections"}
        if write_config:
            with open(self.config_path, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh)
        self.thread = threading.Thread(
            target=LB.run,
            kwargs={"cfg": cfg, "ready": self.ready, "result": self.result,
                    "config_path": self.config_path if write_config else None,
                    "stop": self.stop},
            name="icarus-lb-under-test", daemon=True)
        self.thread.start()
        self.assertTrue(self.ready.wait(timeout=10), "icarus_lb.run never became ready")
        return cfg

    def echo_backend(self, banner: bool = False) -> EchoBackend:
        backend = EchoBackend(banner=banner)
        self.backends.append(backend)
        return backend

    @property
    def proxy_port(self) -> int:
        return self.result["proxy_port"]

    @property
    def control(self) -> str:
        return f"http://127.0.0.1:{self.result['control_port']}"

    def connect(self) -> socket.socket:
        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=5)
        sock.settimeout(5)
        self.clients.append(sock)
        return sock

    def status(self) -> dict:
        code, body = http_json(self.control + "/status")
        self.assertEqual(code, 200)
        return body


class TestProxyForwarding(LbTestBase):
    def test_forwards_tcp_bytes_both_ways(self):
        backend = self.echo_backend()
        self.start_lb([["127.0.0.1", backend.port]])
        sock = self.connect()
        sock.sendall(b"hello")
        self.assertEqual(sock.recv(5), b"hello")
        sock.sendall(b"world")
        self.assertEqual(sock.recv(5), b"world")


class TestLeastConnections(LbTestBase):
    def test_second_connection_goes_to_the_other_backend(self):
        first = self.echo_backend(banner=True)
        second = self.echo_backend(banner=True)
        self.start_lb([["127.0.0.1", first.port], ["127.0.0.1", second.port]])
        held = self.connect()                       # connect, send nothing, hold it open
        held_port = banner_port(recv_line(held))    # the banner proves which backend took it
        other = self.connect()
        other_port = banner_port(recv_line(other))
        self.assertNotEqual(held_port, other_port, "the second client must land on the other backend")
        counts = {b["port"]: b["connections"] for b in self.status()["backends"]}
        self.assertEqual(counts[held_port], 1)
        self.assertEqual(counts[other_port], 1)


class TestDeadBackend(LbTestBase):
    def test_dead_backend_skipped_and_reported(self):
        dead = free_port()                          # bind-then-close: definitely nothing listens here now
        live = self.echo_backend()
        self.start_lb([["127.0.0.1", dead], ["127.0.0.1", live.port]])
        sock = self.connect()
        sock.sendall(b"through")
        self.assertEqual(sock.recv(7), b"through")  # the dead port was skipped, the live one served
        by_port = {b["port"]: b for b in self.status()["backends"]}
        self.assertFalse(by_port[dead]["ok"])
        self.assertTrue(by_port[live.port]["ok"])
        self.assertEqual(by_port[live.port]["connections"], 1)   # the held connection is counted
        self.assertEqual(by_port[dead]["connections"], 0)
        code, body = http_json(self.control + "/health")
        self.assertEqual((code, body), (200, {"ok": True}))
        code, body = http_json(self.control + "/nope")
        self.assertEqual((code, body), (404, {"error": "not found"}))


class TestBackendsHotSwap(LbTestBase):
    def test_post_swaps_backends_and_new_connection_uses_the_new_one(self):
        old = self.echo_backend(banner=True)
        new = self.echo_backend(banner=True)
        self.start_lb([["127.0.0.1", old.port]])
        held = self.connect()
        self.assertEqual(banner_port(recv_line(held)), old.port)
        code, body = http_json(self.control + "/backends",
                               {"backends": [["127.0.0.1", old.port], ["127.0.0.1", new.port]]})
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["backends"], [["127.0.0.1", old.port], ["127.0.0.1", new.port]])
        self.assertEqual({b["port"] for b in self.status()["backends"]}, {old.port, new.port})
        held.sendall(b"still")                      # the old connection finishes on its backend
        self.assertEqual(held.recv(5), b"still")
        hold_old = self.connect()                   # keep old busy so the next client must take new
        self.assertEqual(banner_port(recv_line(hold_old)), old.port)
        newcomer = self.connect()
        self.assertEqual(banner_port(recv_line(newcomer)), new.port)

    def test_invalid_payloads_rejected_and_list_unchanged(self):
        only = self.echo_backend()
        self.start_lb([["127.0.0.1", only.port]])
        for payload in ({"backends": "nope"},                 # not a list
                        {"backends": []},                     # empty
                        {"backends": [["host", 99999]]},      # port out of range
                        {"backends": [["host", "port"]]},     # port not an int
                        {"backends": [["host", 80, "extra"]]},  # wrong arity
                        {"backends": [[7, 80]]}):             # host not a string
            with self.subTest(payload=payload):
                code, body = http_json(self.control + "/backends", payload)
                self.assertEqual(code, 400)
                self.assertIsInstance(body.get("error"), str)
                self.assertTrue(body["error"])
        self.assertEqual({b["port"] for b in self.status()["backends"]}, {only.port},
                         "the in-memory list must be unchanged after 400s")
        sock = self.connect()                       # and the proxy still serves the original backend
        sock.sendall(b"x")
        self.assertEqual(sock.recv(1), b"x")

    def test_post_persists_to_the_config_file(self):
        first = self.echo_backend()
        second = self.echo_backend()
        self.start_lb([["127.0.0.1", first.port]])
        code, _ = http_json(self.control + "/backends",
                            {"backends": [["127.0.0.1", first.port], ["127.0.0.1", second.port]]})
        self.assertEqual(code, 200)
        with open(self.config_path, encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertEqual(saved["backends"], [["127.0.0.1", first.port], ["127.0.0.1", second.port]])
        self.assertEqual(saved["listen"], {"host": "127.0.0.1", "port": 0})
        self.assertEqual(saved["mode"], "least-connections")


class TestConfig(unittest.TestCase):
    def test_missing_file_uses_defaults_and_is_not_written(self):
        with tempfile.TemporaryDirectory(prefix="icarus_lb_cfg_") as tmp:
            path = os.path.join(tmp, "sub", "config.json")
            cfg = LB.load_config(path)
            self.assertEqual(cfg, LB.DEFAULTS)
            self.assertFalse(os.path.exists(path), "a missing config file must not be created")

    def test_file_overrides_defaults(self):
        with tempfile.TemporaryDirectory(prefix="icarus_lb_cfg_") as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"listen": {"host": "127.0.0.1", "port": 1234},
                           "backends": [["10.0.0.1", 1]]}, fh)
            cfg = LB.load_config(path)
            self.assertEqual(cfg["listen"], {"host": "127.0.0.1", "port": 1234})
            self.assertEqual(cfg["backends"], [["10.0.0.1", 1]])
            self.assertEqual(cfg["mode"], "least-connections")   # untouched keys keep their defaults

    def test_argv_wins_over_env_wins_over_default(self):
        with tempfile.TemporaryDirectory(prefix="icarus_lb_cfg_") as tmp:
            argv_path = os.path.join(tmp, "argv.json")
            env_path = os.path.join(tmp, "env.json")
            old = os.environ.get(LB.ENV_CONFIG)
            os.environ[LB.ENV_CONFIG] = env_path
            try:
                self.assertEqual(LB.resolve_config_path(argv_path), argv_path)
                self.assertEqual(LB.resolve_config_path(None), env_path)
                del os.environ[LB.ENV_CONFIG]
                self.assertEqual(LB.resolve_config_path(None), LB.default_config_path())
            finally:
                if old is None:
                    os.environ.pop(LB.ENV_CONFIG, None)
                else:
                    os.environ[LB.ENV_CONFIG] = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
