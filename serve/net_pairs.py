# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Helper PC column's web layer (ENDPOINTS-plan.md phase 2): this PC's pairing state, pairing codes, and the
helper service.  Pairing itself stays the engine's - `icarus-net-worker --pair` shows a code that pairs ONE host
within ten minutes and exits, `icarus-engine --net-pair HOST:PORT` reads a code from stdin, `--net-check` says
whether this PC is paired (0 yes / 3 not paired / 4 no answer), and `--net-info HOST:PORT` asks a paired helper
for its machine info - so every route here shells out to those binaries the way setup.py's pair_helper does, and
settings.json's `net_helpers` stays the list the engine's --net-helper and setup.py both read.  Nothing here
reimplements the TLS pairing protocol, and no code is stored: the engine's TLS store owns pairing, a code is
single-use and expires on its own."""
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from serve import net_discover, net_helper, net_pool, places
from serve import settings as settings_mod

_ROOT = Path(__file__).resolve().parents[1]   # the repo root: serve/'s parent, engine/ beside it
_TTL = 30.0                                   # a pair's probe is cached this long, so a poll never waits on a subprocess
_CODE_RATE_S = 15.0                           # the shortest gap between two shown codes (a code is good for 10 min)
_SCAN_TTL = 60.0

# `icarus-net-worker --pair` prints "Pairing code, good for one host within 10 minutes:", a blank line, then the
# code on its own indented line (net_worker_main.cpp): 26 letters and digits in hyphen-separated groups of four
# (e.g. 3NJ9-K5PV-XCVY-35ZM-FKST-9QNW-SF) - the hyphens are display formatting; --net-pair takes the code as typed.
_CODE_RE = re.compile(r"Pairing code[^\n]*\n\s*\n\s*([A-Za-z0-9-]{8,})")

_cache = {}            # address -> (when, probe dict)
_refreshing = set()    # addresses a background thread is probing right now
_lock = threading.Lock()
_last_code_at = 0.0
_scan_cache = (0.0, [])


class _Unreachable(Exception):
    """The engine binary could not run or timed out - an address we could not ask, not an answer."""


def _binaries():
    """(icarus-engine, icarus-net-worker, env): the engine/ folder beside serve/, with BUILD.json's lib_dirs on
    LD_LIBRARY_PATH the way setup.py's engine_env does - the binaries link the Intel LLVM runtime."""
    eng = _ROOT / "engine"
    env = dict(os.environ)
    try:
        lib_dirs = json.loads((eng / "BUILD.json").read_text(encoding="utf-8")).get("lib_dirs") or []
    except (OSError, ValueError):
        lib_dirs = []
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*lib_dirs, env.get("LD_LIBRARY_PATH", "")])
    return eng / "icarus-engine", eng / "icarus-net-worker", env


def _read_settings():
    try:
        s = settings_mod.load(places.settings_path(), strict=False)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_settings(s):
    settings_mod.save(places.settings_path(), s)


def _where(address):
    """HOST or HOST:PORT -> (HOST:PORT, None), or (None, why-not): net_helper.split_address decides."""
    got = net_helper.split_address(address)
    return (f"{got[0]}:{got[1]}", None) if got else (None, "that is not a helper address: send HOST or HOST:PORT")


def _run(args, env, timeout, stdin_text=None):
    try:
        return subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout, input=stdin_text)
    except subprocess.TimeoutExpired:
        raise _Unreachable(f"the engine binary timed out after {timeout} s")
    except OSError as e:
        raise _Unreachable(f"the engine binary did not run: {e}")


def _detail(text):
    lines = (text or "").strip().splitlines()
    return lines[-1] if lines else None


def _local_address():
    try:
        addrs = net_helper.addresses()
        return addrs[0] if addrs else ""
    except Exception:
        return ""


# -- the probe: one helper's state, cached and refreshed in the background -------------------------------

def probe(address, timeout=12):
    """net_helper.ask_machine's state (ok / unpaired / old / away) plus, when ok, the round trip, the link speed
    and the experts this helper can hold - the same numbers setup.py's find_helper shows."""
    exe, _worker, env = _binaries()
    where, err = _where(address)
    if err:
        return {"address": address, "state": "bad-address", "detail": err}
    state, info = net_helper.ask_machine(exe, env, where, timeout=timeout)
    out = {"address": address, "where": where, "state": state}
    if state == "ok" and info:
        out["rtt_ms"] = info.get("rtt_ms")
        out["mb_s"] = info.get("mb_s")
        out["ram_free"] = info.get("ram_free")
        out["vram_free"] = info.get("vram_free")
        try:
            out["expert_gb"] = round(net_helper.expert_gb(info), 1)
            out["too_slow"] = bool(net_helper.too_slow(info))
        except Exception:
            pass
    return out


def _refresh(address):
    try:
        out = probe(address)
    except _Unreachable as e:
        out = {"address": address, "state": "away", "detail": str(e)}
    except Exception as e:                                    # a bug here must not take the page down
        out = {"address": address, "state": "error", "detail": str(e)[:200]}
    _cache[address] = (time.time(), out)
    with _lock:
        _refreshing.discard(address)


def _cached(address):
    """The cached probe, refreshed by a background thread when older than _TTL: the first poll says "checking",
    every poll after it says the answer, and no request ever waits on a subprocess."""
    now = time.time()
    ent = _cache.get(address)
    if ent and now - ent[0] < _TTL:
        return ent[1]
    with _lock:
        if address not in _refreshing and not (ent and now - ent[0] < _TTL):
            _refreshing.add(address)
            threading.Thread(target=_refresh, args=(address,), daemon=True).start()
    if ent:
        stale = dict(ent[1])
        stale["stale"] = True
        return stale
    return {"address": address, "state": "checking"}


def _invalidate(address):
    with _lock:
        for key in [k for k in _cache if k == address or str(k).rsplit(":", 1)[0] == str(address).rsplit(":", 1)[0]]:
            _cache.pop(key, None)


# -- the routes ------------------------------------------------------------------------------------------

def helpers_view(svc=None):
    """GET /helpers: this PC's role, its helper service, and every paired helper's current state.  The live load
    (the VRAM/RAM a helper's worker reports to the engine) is /metrics' helpers[] - the UI joins the two by
    address, so a pair that is away still shows its address and state instead of vanishing."""
    s = _read_settings()
    role = s.get("local_role")
    if role not in ("main", "helper"):
        role = "helper" if net_helper.is_on() else "main"
    cfg = {}
    if svc is not None:
        try:
            cfg = net_pool.run_config(svc)
        except Exception:
            cfg = {}
    return {
        "local_role": role,
        "address": _local_address(),
        "helper_service": {"on": bool(net_helper.is_on()), "port": net_helper.PORT, "unit": net_helper.UNIT},
        "gpu_helpers": [str(g) for g in (cfg.get("gpu_helpers") or [])],
        "pairs": [_cached(a) for a in (s.get("net_helpers") or []) if isinstance(a, str)],
    }


def pair_code():
    """GET /helpers/pair-code - the helper side of pairing: `icarus-net-worker --pair` shows a code that pairs ONE
    host within ten minutes and exits.  Needs the helper service running here (setup.py --helper on), the same
    precondition the CLI has; a code is single-use, so showing a new one does not break an existing pair."""
    global _last_code_at
    if not net_helper.is_on():
        return 409, {"error": {"message": "the helper service is not running on this PC - start it with: python3 setup.py --helper on"}}
    now = time.time()
    if now - _last_code_at < _CODE_RATE_S:
        return 429, {"error": {"message": "a code was just shown - it is good for ten minutes and one host; use that one"}}
    _exe, worker, env = _binaries()
    try:
        r = _run([str(worker), "--pair"], env, 30)
    except _Unreachable as e:
        return 502, {"error": {"message": f"the worker did not show a code: {e}"}}
    m = _CODE_RE.search(r.stdout or "")
    code = m.group(1) if m else None
    if r.returncode != 0:
        return 502, {"error": {"message": _detail(r.stderr or r.stdout) or f"the worker failed (rc {r.returncode})"}}
    if not code:
        # rc 0 but no recognisable code: the worker's output format changed under this build - say that instead of
        # echoing its hint line, which reads like an instruction to run when it is only explanation
        return 502, {"error": {"message": "the worker ran but showed no code this build recognises - its output format changed"}}
    _last_code_at = now
    addr = _local_address()
    where = f"{addr}:{net_helper.PORT}" if addr else f"THIS-PC:{net_helper.PORT}"
    return 200, {"code": code, "expires_in": 600, "address": where,
                 "command": f"icarus-engine --net-pair {where}",
                 "note": "on the other PC: enter this address and the code under Helper PC > Pair, or run the command there"}


def pair(req):
    """POST /helpers/pair {address, code} - the main side, setup.py's pair_helper over HTTP: --net-check first, so
    an unreachable helper says so instead of blaming the code; then --net-pair with the code on stdin.  A success
    goes into settings.json's net_helpers the way remember_helper keeps it (most recent first, four at most)."""
    address = str(req.get("address") or "").strip()
    code = str(req.get("code") or "").strip()
    where, err = _where(address)
    if err:
        return 400, {"error": {"message": err}}
    if not code:
        return 400, {"error": {"message": "the code the helper shows (icarus-net-worker --pair on it)"}}
    exe, _worker, env = _binaries()
    try:
        r = _run([str(exe), "--net-check", where], env, 10)
    except _Unreachable as e:
        return 504, {"error": {"message": f"{where} did not answer: {e}"}}
    if r.returncode == 0:
        _remember(where)
        return 200, {"ok": True, "address": where, "state": "ok", "note": "already paired"}
    if r.returncode == 4:
        return 504, {"error": {"message": f"{where} did not answer - is the helper running there (python3 setup.py --helper on), and is its firewall open?"}}
    if r.returncode not in (2, 3):
        return 502, {"error": {"message": _detail(r.stderr or r.stdout) or f"--net-check failed ({r.returncode})"}}
    # rc 3: not paired yet - the code's turn
    try:
        r = _run([str(exe), "--net-pair", where], env, 40, stdin_text=code + "\n")
    except _Unreachable as e:
        return 504, {"error": {"message": f"{where} did not answer: {e}"}}
    if r.returncode != 0:
        return 403, {"error": {"message": _detail(r.stderr or r.stdout) or "not paired: the code is wrong or expired"}}
    _remember(where)
    _invalidate(where)
    return 200, {"ok": True, "address": where, "state": "ok"}


def _remember(where):
    """settings.json's net_helpers, kept the way setup.py's remember_helper keeps it: most recent first, four at
    most - the engine's --net-helper and setup.py both read this list."""
    s = _read_settings()
    known = [a for a in (s.get("net_helpers") or []) if isinstance(a, str)]
    host = where.rsplit(":", 1)[0]
    known = [a for a in known if a != where and a.rsplit(":", 1)[0] != host]
    s["net_helpers"] = [where, *known][:4]
    _write_settings(s)
    _invalidate(where)


def unpair(req):
    """POST /helpers/unpair {address} - drops the helper from THIS PC's list.  The engine's CLI has no unpair on
    the helper's side: its record of this PC stays until its next --pair or `setup.py --helper off`, so removing
    a pair here stops this PC from using that helper and nothing more.  Idempotent: an address that is not in the
    list is a no-op, not an error."""
    address = str(req.get("address") or "").strip()
    where, err = (None, None)
    if address:
        where, err = _where(address)
        if err:
            return 400, {"error": {"message": err}}
    s = _read_settings()
    known = [a for a in (s.get("net_helpers") or []) if isinstance(a, str)]
    host = where.rsplit(":", 1)[0] if where else ""
    kept = [a for a in known if a != address and a != where and (not host or a.rsplit(":", 1)[0] != host)]
    removed = len(kept) != len(known)
    if removed:
        s["net_helpers"] = kept
        _write_settings(s)
        _invalidate(address or where or "")
    return 200, {"ok": True, "removed": removed,
                 "note": None if removed else "that address was not in this PC's pair list",
                 "helper_side": "the helper keeps its record until its next --pair or python3 setup.py --helper off"}


def check(req):
    """POST /helpers/check {address} - just the pairing state, as --net-check says it: paired / not paired /
    no answer.  Nothing is written; the UI uses it to re-probe one row on demand."""
    address = str(req.get("address") or "").strip()
    where, err = _where(address)
    if err:
        return 400, {"error": {"message": err}}
    exe, _worker, env = _binaries()
    try:
        r = _run([str(exe), "--net-check", where], env, 10)
    except _Unreachable as e:
        return 200, {"address": where, "state": "away", "detail": str(e)}
    state = {0: "ok", 3: "unpaired", 4: "away"}.get(r.returncode, "error")
    if state == "ok":
        # "Check again" on an ok pair: drop the cached verdict and re-probe right away, so the tile
        # refreshes within seconds instead of waiting for the next /helpers poll to notice the cache.
        _invalidate(address)
        _invalidate(where)
        threading.Thread(target=_refresh, args=[address], daemon=True).start()
    return 200, {"address": where, "state": state, "detail": _detail(r.stdout or r.stderr)}


def local_role(req):
    """POST /helpers/local-role {role} - what the Monitor's role control (monitor-extras.js) sets: a label for
    this PC in settings.json.  It changes nothing about how the engine runs; `python3 setup.py --helper on|off`
    is what starts or stops the helper service."""
    role = str(req.get("role") or "").strip()
    if role not in ("main", "helper"):
        return 400, {"error": {"message": 'the role is "main" or "helper"'}}
    s = _read_settings()
    s["local_role"] = role
    _write_settings(s)
    return 200, {"ok": True, "role": role}


def service(req):
    """POST /helpers/service {action: "on"|"off"} - this PC's helper service, what `setup.py --helper on|off`
    does minus the compile: net_helper.turn_on/turn_off are the very functions the CLI calls, and the worker
    binary in engine/ beside serve/ is the one setup.py already built, so this is seconds, not a build.  A PC
    with no worker binary there gets the console step named, because compiling the engine is setup.py's long
    job, not this endpoint's.  Like /lb/enable this changes this PC's services, so the route only answers the
    server's own page."""
    action = str(req.get("action") or "").strip().lower()
    if action not in ("on", "off"):
        return 400, {"error": {"type": "invalid_request_error", "message": 'the action is "on" or "off"'}}
    if action == "off":
        why = net_helper.turn_off()
        if why:
            return 502, {"error": {"message": f"the helper service could not be stopped: {why}"}}
        return 200, {"ok": True, "action": "off", "on": False,
                     "note": "this PC is no helper: its service is stopped and gone (the pairing and the cached experts stay)"}
    _exe, worker, _env = _binaries()
    if not worker.exists():
        return 409, {"error": {"message": f"{worker} is not there - compile it once from a console: python3 setup.py --helper on"}}
    try:
        lib_dirs = json.loads((_ROOT / "engine" / "BUILD.json").read_text(encoding="utf-8")).get("lib_dirs") or []
    except (OSError, ValueError):
        lib_dirs = []
    why = net_helper.turn_on(worker, lib_dirs, net_helper.worker_args())
    if why:
        return 502, {"error": {"message": f"the helper service could not be started: {why}"}}
    time.sleep(2.0)                     # the way setup.py does it: give the service a moment, then report the truth
    on = net_helper.is_on()
    return (200 if on else 502), {"ok": on, "action": "on", "on": on, "port": net_helper.PORT,
                                  "note": "the helper service is running and starts by itself when you log in" if on
                                  else "the helper service is not running"}


def discover(force=False):
    """GET /helpers/discover - the helper PCs on this LAN.  First a UDP hello to port 41795 (net_discover:
    every current Icarus answers with its address and, when its helper service runs, the worker port to pair
    with), then net_helper.look_for_helpers' TCP connect scan underneath for servers too old to answer.  60 s
    cached, a few seconds the first time.  Candidates come back as HOST:PORT, which the Pair form takes as-is."""
    global _scan_cache
    if not force and time.time() - _scan_cache[0] < _SCAN_TTL:
        return 200, {"candidates": _scan_cache[1], "cached": True}
    found = []
    try:
        for a in net_discover.broadcast(timeout=3.0):
            hp, addr = a.get("helper_port"), str(a.get("address") or "")
            if addr and isinstance(hp, int) and hp > 0:
                found.append(f"{addr}:{hp}")
    except Exception:
        pass                             # no announcers answered: the scan below still covers the LAN
    try:
        hosts = net_helper.look_for_helpers(wait=0.5)
    except Exception:
        hosts = []
    found += [f"{h}:{net_helper.PORT}" for h in hosts]
    cands = []
    for c in found:
        if c not in cands:
            cands.append(c)
    _scan_cache = (time.time(), cands)
    return 200, {"candidates": _scan_cache[1], "cached": False}
