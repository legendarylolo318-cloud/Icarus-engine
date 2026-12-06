#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Least-connections TCP load balancer for pooling Icarus instances, with an HTTP control plane.

    python3 tools/icarus_lb.py [--config PATH]

The proxy (cfg["listen"], default 127.0.0.1:8096) forwards every connection to the backend with the fewest live
connections, round-robin tie-break, trying backends in order with a 3 s connect timeout and skipping dead ones.
The control API (http.server.ThreadingHTTPServer on cfg["control"], loopback by default, no auth, daemon thread)
serves GET /health, GET /status (live TCP probes of every backend plus connection counts) and POST /backends
(validates, hot-swaps the backend list in memory, persists atomically to the config file).  The config comes from
--config PATH, else $ICARUS_LB_CONFIG, else ~/.config/icarus-lb/config.json; a missing file falls back to the
built-in defaults and is never written -- POST /backends is the only write path.  SIGINT/SIGTERM stop cleanly.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_CONFIG_PATH = os.path.join("~", ".config", "icarus-lb", "config.json")
ENV_CONFIG = "ICARUS_LB_CONFIG"
DEFAULTS = {
    "listen": {"host": "127.0.0.1", "port": 8096},
    "backends": [["192.168.1.174", 8095], ["192.168.1.101", 8095]],
    "control": {"host": "127.0.0.1", "port": 8097},
    "mode": "least-connections",
}
CONNECT_TIMEOUT_S = 3.0
PROBE_TIMEOUT_S = 1.0


def default_config_path() -> str:
    return os.path.expanduser(DEFAULT_CONFIG_PATH)


def validate_backends(value):
    """Return [[host, port], ...] or raise ValueError with the reason; a port is an int 1-65535 (never a bool)."""
    if not isinstance(value, list) or not value:
        raise ValueError("backends must be a non-empty list of [host, port]")
    out = []
    for entry in value:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("each backend must be [host, port]")
        host, port = entry
        if not isinstance(host, str) or not host.strip():
            raise ValueError("backend host must be a non-empty string")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("backend port must be an integer in 1-65535")
        out.append([host, port])
    return out


def load_config(path):
    """Read the JSON config; a missing file yields the built-in defaults (and the file is NOT created)."""
    cfg = copy.deepcopy(DEFAULTS)
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: config must be a JSON object")
        for key in ("listen", "control", "mode"):
            if key in data:
                cfg[key] = data[key]
        if "backends" in data:
            cfg["backends"] = data["backends"]
    cfg["backends"] = validate_backends(cfg["backends"])
    return cfg


def save_config(path, cfg):
    """Atomic write (tmp + os.replace) -- the only path that ever writes a config file."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


class ProxyState:
    """The live backend list plus per-backend connection counters; hot-swapped by the control API."""

    def __init__(self, backends):
        self.lock = threading.Lock()
        self.backends = [{"host": h, "port": p, "active": 0} for h, p in backends]
        self.rr_cursor = 0

    def snapshot(self):
        with self.lock:
            return list(self.backends)

    def replace(self, backends):
        """Hot-swap the list; connections already on a backend finish there (they hold their own entry)."""
        with self.lock:
            self.backends = [{"host": h, "port": p, "active": 0} for h, p in backends]
            self.rr_cursor = 0

    def pick_order(self):
        """Backend entries sorted by fewest active connections, round-robin tie-break (as the production proxy)."""
        with self.lock:
            entries = list(self.backends)
            n = len(entries)
            order = sorted(range(n), key=lambda i: (entries[i]["active"], (self.rr_cursor + i) % n))
            self.rr_cursor = (order[0] + 1) % n
            return [entries[i] for i in order]


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (OSError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except OSError:
            pass


def make_client_handler(state: ProxyState):
    async def handle(c_reader: asyncio.StreamReader, c_writer: asyncio.StreamWriter) -> None:
        chosen = None
        b_reader = b_writer = None
        for entry in state.pick_order():
            try:
                b_reader, b_writer = await asyncio.wait_for(
                    asyncio.open_connection(entry["host"], entry["port"]), timeout=CONNECT_TIMEOUT_S)
                chosen = entry
                break
            except (OSError, asyncio.TimeoutError):
                continue
        if chosen is None or b_reader is None or b_writer is None:
            c_writer.close()
            return
        chosen["active"] += 1
        try:
            await asyncio.gather(pipe(c_reader, b_writer), pipe(b_reader, c_writer))
        finally:
            chosen["active"] -= 1
            for w in (c_writer, b_writer):
                try:
                    w.close()
                except OSError:
                    pass
    return handle


def probe_backend(entry):
    """Live TCP connect probe (1.0 s timeout); returns True when the backend accepts."""
    try:
        with socket.create_connection((entry["host"], entry["port"]), timeout=PROBE_TIMEOUT_S):
            return True
    except OSError:
        return False


def make_control_handler(state: ProxyState, cfg: dict, config_path, started: float):
    class ControlHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # silence the default stderr request log
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _status(self):
            entries = state.snapshot()
            with ThreadPoolExecutor(max_workers=max(1, len(entries))) as pool:
                oks = list(pool.map(probe_backend, entries))
            listen = cfg["listen"]
            return {
                "listen": f"{listen['host']}:{listen['port']}",
                "mode": cfg.get("mode", "least-connections"),
                "uptime_s": time.monotonic() - started,
                "backends": [
                    {"host": e["host"], "port": e["port"], "connections": e["active"], "ok": ok}
                    for e, ok in zip(entries, oks)
                ],
            }

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True})
            elif self.path == "/status":
                self._send(200, self._status())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/backends":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"null")
            except (ValueError, TypeError):
                self._send(400, {"error": "body must be a JSON object"})
                return
            try:
                backends = validate_backends(body.get("backends") if isinstance(body, dict) else body)
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
                return
            state.replace([(h, p) for h, p in backends])
            if config_path:
                new_cfg = dict(cfg)
                new_cfg["backends"] = backends
                try:
                    save_config(config_path, new_cfg)
                except OSError as exc:
                    self._send(500, {"error": f"could not persist config: {exc}"})
                    return
            self._send(200, {"ok": True, "backends": backends})

    return ControlHandler


async def _serve(state: ProxyState, cfg: dict) -> asyncio.AbstractServer:
    listen = cfg["listen"]
    server = await asyncio.start_server(make_client_handler(state), listen["host"], listen["port"])
    return server


def run(cfg: dict, ready: threading.Event | None = None, result: dict | None = None,
        config_path: str | None = None, stop: threading.Event | None = None) -> None:
    """Start the control API and the proxy, then block until SIGINT/SIGTERM or `stop` is set.

    `result` (optional, mutable) receives {"proxy": <asyncio server>, "proxy_port": <int>, "control_port": <int>}
    once both listeners are up, so tests can bind port 0 and learn the ephemeral ports.  `ready` is set at the
    same point.  `stop` (optional) is a threading.Event a caller thread can set to shut the balancer down.
    The proxy keeps running on its chosen backend for connections already established; the control
    API's POST /backends only affects new connections.
    """
    state = ProxyState([(h, p) for h, p in cfg["backends"]])
    started = time.monotonic()

    control = ThreadingHTTPServer((cfg["control"]["host"], cfg["control"]["port"]),
                                  make_control_handler(state, cfg, config_path, started))
    control.daemon_threads = True
    control_thread = threading.Thread(target=control.serve_forever, name="icarus-lb-control", daemon=True)
    control_thread.start()

    if result is not None:
        result["control_port"] = control.server_address[1]

    async def main() -> None:
        astop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, astop.set)
            except (ValueError, RuntimeError):
                pass  # not the main thread (in-process test use): signals stay with the interpreter
        if stop is not None:
            stop_event = stop

            def _watch():
                stop_event.wait()
                try:
                    loop.call_soon_threadsafe(astop.set)
                except RuntimeError:
                    pass  # the loop already closed on the way out
            threading.Thread(target=_watch, name="icarus-lb-stop", daemon=True).start()
        server = await _serve(state, cfg)
        if result is not None:
            result["proxy"] = server
            result["proxy_port"] = server.sockets[0].getsockname()[1]
        listen = cfg["listen"]
        print(f"icarus-lb listening on {listen['host']}:{result['proxy_port'] if result else listen['port']}"
              f" -> {[(e['host'], e['port']) for e in state.snapshot()]}", flush=True)
        if ready is not None:
            ready.set()
        await astop.wait()
        server.close()
        await server.wait_closed()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        control.shutdown()
        control.server_close()
        control_thread.join(timeout=5)


def resolve_config_path(argv_path: str | None = None) -> str:
    """--config PATH wins over $ICARUS_LB_CONFIG, which wins over the default location."""
    return argv_path or os.environ.get(ENV_CONFIG) or default_config_path()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="icarus_lb.py",
        description="Least-connections TCP load balancer for Icarus instances, with an HTTP control plane.")
    parser.add_argument("--config", metavar="PATH", default=None,
                        help=f"config JSON (default: $ICARUS_LB_CONFIG, else {default_config_path()})")
    args = parser.parse_args(argv)
    path = resolve_config_path(args.config)
    cfg = load_config(path)
    run(cfg, config_path=path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
