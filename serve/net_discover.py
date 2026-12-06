# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""icarus-disc: the UDP hello behind the Helper PC column's Scan LAN (serve/net_discover.py, port 41795).

Every Icarus server runs a small responder (start(): one daemon thread) that answers a {"q": "icarus-hello"}
datagram with this server's address, name, version, role, whether it has paired helpers, and - when this PC's
helper service runs - the worker port a peer should pair with.  net_pairs.discover() broadcasts the hello,
collects the answers for a few seconds, and still runs its TCP connect scan underneath for servers too old to
answer.  The responder only answers: it never pairs, never starts a helper, never writes.  A port it cannot
bind (another Icarus on this PC, a stale process) costs the broadcast shortcut and nothing more.
"""
import json
import socket
import threading
import time
from pathlib import Path

PORT = 41795
Q = "icarus-hello"

_responder = None
_lock = threading.Lock()


def this_info() -> dict:
    """What this server announces.  Best effort: every field falls back rather than raises, because the
    responder thread must survive whatever the settings or the helper service are doing."""
    from serve import net_helper, net_pairs      # inside: net_pairs announces through this module
    info = {"q": Q, "address": "", "name": socket.gethostname(), "version": "",
            "role": "main", "paired": False, "helper_port": 0}
    try:
        info["address"] = net_pairs._local_address()
    except Exception:
        pass
    try:
        s = net_pairs._read_settings()
        if s.get("local_role") in ("main", "helper"):
            info["role"] = s["local_role"]
        info["paired"] = bool(s.get("net_helpers"))
    except Exception:
        pass
    try:
        if net_helper.is_on():
            info["helper_port"] = net_helper.PORT
    except Exception:
        pass
    try:
        build = json.loads((Path(__file__).resolve().parent.parent / "engine" / "BUILD.json")
                           .read_text(encoding="utf-8"))
        info["version"] = str(build.get("version") or "")
    except Exception:
        pass
    return info


def start(port: int = PORT, info_fn=None):
    """Start the responder thread; returns the bound socket (port 0 gives an ephemeral one, for tests), or
    None when the port is taken.  Idempotent: a second call returns the first socket."""
    global _responder
    with _lock:
        if _responder is not None:
            return _responder
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("0.0.0.0", port))
        except OSError:
            sock.close()
            return None
        _responder = sock
        threading.Thread(target=_answer, args=(sock, info_fn or this_info), daemon=True).start()
        return sock


def _answer(sock, info_fn) -> None:
    while True:
        try:
            data, addr = sock.recvfrom(2048)
        except OSError:
            return                        # the socket is closed: the responder is done
        try:
            req = json.loads(data.decode("utf-8", "replace"))
            if not isinstance(req, dict) or req.get("q") != Q:
                continue
            info = dict(info_fn())
            info["q"] = Q
            sock.sendto(json.dumps(info).encode("utf-8"), addr)
        except Exception:
            continue                     # one bad datagram must not end the announcement


def _targets(port: int) -> list:
    """The limited broadcast plus every local network's directed broadcast - routers do not forward the
    former, so a PC on another subnet still hears the directed copy."""
    out = [("255.255.255.255", port)]
    try:
        from serve import net_helper
        for x in net_helper.networks():
            b = getattr(x.network, "broadcast_address", None)
            if b is not None:
                out.append((str(b), port))
    except Exception:
        pass
    return out


def broadcast(timeout: float = 3.0, port: int = PORT, targets=None) -> list:
    """Ask every Icarus on the LAN to identify itself; returns the answers, each a dict with at least an
    "address".  Silent when nobody answers - the caller falls back to its TCP scan."""
    tgts = _targets(port) if targets is None else list(targets)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    out, seen = [], set()
    try:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        except OSError:
            pass
        s.bind(("0.0.0.0", 0))
        s.settimeout(0.25)
        hello = json.dumps({"q": Q}).encode("utf-8")
        for host, p in tgts:
            try:
                s.sendto(hello, (host, p))
            except OSError:
                pass
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                data, addr = s.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                d = json.loads(data.decode("utf-8", "replace"))
            except Exception:
                continue
            if not isinstance(d, dict) or d.get("q") != Q:
                continue
            a = str(d.get("address") or "")
            if not a or a in seen:
                continue
            seen.add(a)
            out.append(d)
    finally:
        s.close()
    return out