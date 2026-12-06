# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Monitor's Reverse-proxy card (serve/lb_control.py): what icarus-lb.service is doing right now, and the
switch that starts or stops it.

GET  /lb/status  ->  the payload monitor-extras.js renders: enabled, listen, service, backends
                     [{host, connections, ok}], slots, pcs, pool_ceiling.
POST /lb/enable  ->  {"enabled": true|false}: systemctl --user start/stop icarus-lb.service, then read the
                     state back so the switch never lies about what took.

The load balancer itself is the stock /home/hsky/icarus-lb.py or the repo's tools/icarus_lb.py, which adds a
control API on 127.0.0.1:8097.  Status is assembled from whichever is there:
  1. the control API's /status - live per-backend connection counts;
  2. otherwise the shared config file (~/.config/icarus-lb/config.json, the same one tools/icarus_lb.py
     reads) for the backend list, and a TCP connect probe per backend for its health - so connections stay
     null and the card shows "–" with OK/Failover badges even for the stock proxy.
Every probe has a short timeout and the server is threaded, so a dead PC costs about a second, not the page.
"""
import json
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UNIT = "icarus-lb.service"
DEFAULT_CONFIG = Path.home() / ".config" / "icarus-lb" / "config.json"
_DEFAULTS = {"listen": {"host": "127.0.0.1", "port": 8096}, "backends": [],
             "control": {"host": "127.0.0.1", "port": 8097}, "mode": "least-connections"}

_sleep = time.sleep          # tests swap this out
_run = subprocess.run        # tests swap this out too


def _config_path() -> Path:
    env = os.environ.get("ICARUS_LB_CONFIG")
    return Path(env) if env else DEFAULT_CONFIG


def read_config() -> dict:
    """The load balancer's config file: listen, backends, control.  A missing or malformed file costs the
    backend list and nothing more - the defaults are what the stock proxy hardcodes."""
    cfg = json.loads(json.dumps(_DEFAULTS))        # a deep copy: callers may edit what they get back
    try:
        raw = json.loads(_config_path().read_text(encoding="utf-8"))
    except Exception:
        return cfg
    if not isinstance(raw, dict):
        return cfg
    for key in ("listen", "control"):
        v = raw.get(key)
        if isinstance(v, dict) and v.get("host") and isinstance(v.get("port"), int):
            cfg[key] = {"host": str(v["host"]), "port": int(v["port"])}
    backs = raw.get("backends")
    if isinstance(backs, list):
        good = []
        for b in backs:
            if isinstance(b, (list, tuple)) and len(b) == 2 and isinstance(b[0], str) and isinstance(b[1], int):
                good.append([b[0], int(b[1])])
        cfg["backends"] = good
    if isinstance(raw.get("mode"), str):
        cfg["mode"] = raw["mode"]
    return cfg


def service_state() -> str:
    """systemctl --user is-active for icarus-lb.service: "active", "inactive", "failed", … or "unknown" when
    systemctl itself did not run (no systemd on this PC)."""
    try:
        r = _run(["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True, timeout=10)
        s = (r.stdout or "").strip()
        return s if s in ("active", "inactive", "failed", "activating", "deactivating", "unknown") else "unknown"
    except Exception:
        return "unknown"


def _probe(host: str, port: int, timeout: float = 1.0) -> bool:
    """A TCP connect is all the card's OK/Failover badge needs; nothing is sent, so a real engine never sees it."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _control_status(cfg: dict, timeout: float = 1.5):
    """tools/icarus_lb.py's control API, when this PC runs the repo load balancer.  None when nothing answers."""
    import urllib.request
    c = cfg["control"]
    try:
        with urllib.request.urlopen(f"http://{c['host']}:{c['port']}/status", timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        return d if isinstance(d, dict) and isinstance(d.get("backends"), list) else None
    except Exception:
        return None


def _engine_slots(svc) -> int | None:
    """The engine's parallel-slot count.  StrataEngine holds it as .batch (INFO batch_slots / the run config's
    "parallel") and knows it even while idle; Service itself has no .batch, so both places are checked."""
    for obj in (svc, getattr(svc, "engine", None)):
        n = int(getattr(obj, "batch", 0) or 0)
        if n > 0:
            return n
    return None


def status(svc=None) -> dict:
    """GET /lb/status - the Monitor's Reverse-proxy card.  `svc` only contributes the engine's parallel-slot
    count (svc.engine.batch, known even while idle); everything else is this PC's own load balancer."""
    cfg = read_config()
    state = service_state()
    ctl = _control_status(cfg) if state == "active" else None
    if ctl is not None:
        backends = [{"host": f"{b.get('host')}:{b.get('port')}",
                     "connections": b.get("connections"),
                     "ok": bool(b.get("ok"))}
                    for b in ctl["backends"] if isinstance(b, dict)]
    else:
        listed = cfg["backends"]
        if listed:
            with ThreadPoolExecutor(max_workers=min(8, len(listed))) as ex:
                oks = list(ex.map(lambda hp: _probe(hp[0], hp[1]), listed))
            backends = [{"host": f"{hp[0]}:{hp[1]}", "connections": None, "ok": ok}
                        for hp, ok in zip(listed, oks)]
        else:
            backends = []
    slots = _engine_slots(svc)
    pcs = len(backends) or None
    return {"enabled": state == "active",
            "listen": f"{cfg['listen']['host']}:{cfg['listen']['port']}",
            "service": state,
            "backends": backends,
            "slots": slots,
            "pcs": pcs,
            "pool_ceiling": slots * pcs if slots and pcs else None}


def enable(req) -> tuple:
    """POST /lb/enable {"enabled": bool} - start or stop icarus-lb.service, wait a beat, and read the state
    back: the switch reports what the unit is doing, not what systemctl exited with.  `Restart=always` means a
    plain kill would bounce the proxy back; systemctl stop is the only honest off switch."""
    en = req.get("enabled") if isinstance(req, dict) else None
    if not isinstance(en, bool):
        return 400, {"error": {"type": "invalid_request_error",
                               "message": 'send {"enabled": true} or {"enabled": false}'}}
    action = "start" if en else "stop"
    try:
        r = _run(["systemctl", "--user", action, UNIT], capture_output=True, text=True, timeout=60)
    except Exception as e:
        return 502, {"error": {"type": "server_error", "message": f"systemctl did not run: {e}"}}
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip() or f"systemctl --user {action} {UNIT} failed"
        return 502, {"error": {"type": "server_error", "message": msg}}
    _sleep(0.6)                       # Restart=always and the proxy's bind need a moment before is-active means anything
    state = service_state()
    if state != ("active" if en else "inactive"):
        return 502, {"error": {"type": "server_error",
                               "message": f"the unit is {state} after {action}"}}
    return 200, {"ok": True, "enabled": state == "active", "service": state}