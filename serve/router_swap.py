# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/router_swap.py - the in-place model swap of router mode (step 1 of ROUTER-MODE-plan.md).

POST /models/load for a model that is not the active one used to answer 501 and name the setup.py
command that would swap by hand. This module performs the swap in place instead: find the run config
that starts the target model, validate it BEFORE anything is touched, answer 200 {"status":
"swapping"}, then on a background thread drain the server (in-flight turns finish, new requests get
503 server_draining), close the engine and os.execv this very process into the target config.

Re-exec keeps the PID - the setup.py that started the server sits in wait() on it - and the inherited
fds, so the parent never notices and the engine log stays one file. The new process comes up lazy
(first request loads the model) exactly like a normal start, and autotune re-resolves for the machine.

Everything destructive goes through injectable hooks (sleep/now/spawn/execv/exit/log/python), so
tools/test_router_swap.py exercises the whole sequence against fakes: no test ever re-execs, drains,
closes or loads a real engine, and no test touches the live server or the real ~/.config/xestrata.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

from serve import net_pool, places

SERVER_PY = Path(__file__).resolve().with_name("server.py")

SWAP_DRAIN_TIMEOUT_S = 300.0     # same bound as UNLOAD_WAIT_S (#1997): a long turn may still be running
SWAP_POLL_S = 0.5
CONFIG_GLOB = "xestrata-*.json"                  # setup.model_config_files' pattern, kept local below
SHARED_SETTINGS_SUFFIX = ".shared-settings.json"
MARKER_NAME = "swap-status.json"


def _log(msg):
    print(msg, flush=True)               # the server's stdout is its engine log file


def _spawn(fn):
    threading.Thread(target=fn, daemon=True, name="router-swap").start()


def default_hooks() -> dict:
    """The real world. Tests replace entries; start_swap/execute_swap only ever act through these."""
    return {"sleep": time.sleep, "now": time.monotonic, "spawn": _spawn, "execv": os.execv,
            "exit": os._exit, "log": _log, "python": sys.executable}


# --------------------------------------------------------------------------- finding the target's run config

def config_dir(svc) -> Path:
    """The folder the run configs live in: beside the server's own config, else the user's config dir."""
    p = getattr(svc, "config_path", None)
    if p:
        try:
            return Path(str(p)).parent
        except (TypeError, ValueError):
            pass
    return places.user_dir("config")


def model_config_files(folder) -> list:
    """The run configs of a folder. setup.py's model_config_files rule (xestrata-*.json, minus the
    shared-settings sidecars) kept local so the server never has to import the installer module."""
    try:
        return [p for p in sorted(Path(folder).glob(CONFIG_GLOB))
                if not p.name.endswith(SHARED_SETTINGS_SUFFIX)]
    except OSError:
        return []


def read_config(path) -> dict:
    """A run config's JSON - setup.saved_config's rules: utf-8-sig, dict or {}."""
    try:
        old = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return old if isinstance(old, dict) else {}


def config_identity(cfg: dict):
    """-> (shard_paths, pack_folder_name): what a run config identifies a model by. The --native path is
    expanded to its shard set exactly the way net_pool._active_id expands it, so the two agree."""
    args = cfg.get("args") or []
    native = pack = None
    for i, a in enumerate(args):
        if a == "--native" and i + 1 < len(args):
            native = str(args[i + 1])
        elif a == "--pack" and i + 1 < len(args):
            pack = str(args[i + 1])
    shards = {str(Path(p)) for p in net_pool._shard_paths(native)} if native else set()
    return shards, (Path(pack).name if pack else None)


def find_config_for(row, folder) -> Path | None:
    """The run config that would start `row` - the reverse of net_pool._active_id. Several configs may
    match (the same model set up twice); the newest wins. None when none does: the model was never run
    through setup.py, and only setup.py knows how to build its run config."""
    want = {str(f) for f in (row.get("_files") or ())}
    if not want and row.get("path"):
        want = {str(row["path"])}
    want_pack = str(row.get("_match") or "").lower() if row.get("family") == "pack" else None
    best, best_mt = None, -1.0
    for p in model_config_files(folder):
        cfg = read_config(p)
        if not cfg:
            continue
        shards, cfg_pack = config_identity(cfg)
        hit = bool(shards & want) if want and shards else False
        if not hit and want_pack and cfg_pack and cfg_pack.lower() == want_pack:
            hit = True
        if not hit:
            name = str(cfg.get("model_name") or "").lower()
            hit = bool(name) and name in (str(row.get("_match") or "").lower(),
                                          str(row.get("id") or "").lower())
        if hit:
            try:
                mt = p.stat().st_mtime
            except OSError:
                mt = 0.0
            if mt >= best_mt:
                best, best_mt = p, mt
    return best


def validate_target(cfg_path):
    """-> (cfg, ""). cfg is {} plus a reason when the target cannot start. Runs BEFORE anything is
    destructive: a bad target must be answerable with 503 while the old model still serves."""
    p = Path(cfg_path)
    cfg = read_config(p)
    if not cfg:
        return {}, f"{p} cannot be read as a run config"
    args = [str(a) for a in (cfg.get("args") or [])]
    model_at = None
    for i, a in enumerate(args):
        if a in ("--pack", "--native") and i + 1 < len(args):
            model_at = args[i + 1]
            break
    if not model_at:
        return {}, f"{p} names no model (--pack/--native) in its args"
    exe = str(cfg.get("exe") or "")
    if not exe or not Path(exe).exists():
        return {}, f"the engine {exe or '(none in the config)'} does not exist - run setup.py for this model once"
    tok = str(cfg.get("tokenizer") or "")
    if tok and not (Path(tok) / "vocab.json").exists():
        return {}, f"the tokenizer folder {tok} has no vocab.json"
    if not Path(model_at).exists():
        return {}, f"the model path {model_at} does not exist (moved or deleted?)"
    return cfg, ""


# --------------------------------------------------------------------------- the execv argv + the marker

def build_argv(target_cfg, argv=None) -> list:
    """The re-exec command line: this server's own argv with --config replaced by the target and --open
    dropped (the browser must not reopen on a swap). Everything else - --engine, --port, --host, --gpu,
    --tokenizer, api-key flags - is preserved: the swap changes the model, not how the server is
    exposed. argv defaults to sys.argv; the result starts with server.py's path - execute_swap puts the
    interpreter in front of it, as os.execv's argv[0] convention requires."""
    argv = list(sys.argv if argv is None else argv)
    out = [str(SERVER_PY)]
    i = 1
    while i < len(argv):
        a = str(argv[i])
        if a == "--config":
            i += 2
            continue
        if a.startswith("--config="):
            i += 1
            continue
        if a == "--open":
            i += 1
            continue
        out.append(a)
        i += 1
    out += ["--config", str(target_cfg)]
    return out


def marker_path(folder) -> Path:
    return Path(folder) / MARKER_NAME


def write_marker(folder, hooks, **fields):
    """The swap's paper trail beside the run configs - swapping / aborted / failed - since the re-exec
    itself leaves no record of its decision. Never raises: a marker that cannot be written is logged."""
    data = {"at": time.time(), **fields}
    p = marker_path(folder)
    try:
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, p)
    except OSError as e:
        hooks["log"](f"[router-swap] could not write {p}: {e}")


# --------------------------------------------------------------------------- the swap itself

def wait_idle(svc, hooks, timeout=SWAP_DRAIN_TIMEOUT_S) -> bool:
    """Close admission (begin_drain: new requests get 503 server_draining) and wait for in-flight turns
    to finish - svc.unload() answers "busy" while one runs or waits. True when the server is idle and
    the model can go; False when the wait ran out or the engine kept raising: the caller must undo the
    drain (svc.draining = False) and keep serving the old model."""
    svc.begin_drain()
    deadline = hooks["now"]() + timeout
    while True:
        try:
            r = svc.unload()
        except Exception as e:                                      # noqa: BLE001 - EngineStuck & co.
            hooks["log"](f"[router-swap] the engine refused to unload during the drain: {e}")
            r = "busy"
        if r != "busy":
            return True
        if hooks["now"]() >= deadline:
            hooks["log"](f"[router-swap] no idle turn after {timeout:.0f} s; the swap is aborted and the "
                         f"old model keeps serving")
            return False
        hooks["sleep"](SWAP_POLL_S)


def execute_swap(svc, ctx, hooks) -> bool:
    """The destructive half, on its own thread after the 200 went out: drain -> marker -> close the
    engine -> os.execv into the target config. Returns True only when execv was faked (in production
    execv replaces the process and this never returns); False when the swap aborted - the server keeps
    serving the old model, draining undone."""
    log = hooks["log"]
    folder, target = ctx["folder"], ctx["target"]
    log(f"[router-swap] swapping to {ctx['mid']} ({ctx.get('title') or ''}): {target}")
    if not wait_idle(svc, hooks, ctx.get("timeout", SWAP_DRAIN_TIMEOUT_S)):
        svc.draining = False
        write_marker(folder, hooks, state="aborted", model=ctx["mid"],
                     reason="the drain wait ran out - a request was still running")
        return False
    write_marker(folder, hooks, state="swapping", model=ctx["mid"], target=str(target))
    engine = getattr(svc, "engine", None)
    if engine is not None and hasattr(engine, "close"):
        try:
            engine.close()          # QUIT -> terminate -> kill, 20 s each; raises EngineStuck when it lingers
        except Exception as e:                                          # noqa: BLE001
            log(f"[router-swap] the engine would not close ({e}); the swap is aborted and the old model "
                f"keeps serving")
            svc.draining = False
            write_marker(folder, hooks, state="aborted", model=ctx["mid"], reason=str(e))
            return False
    try:
        cleanup = list(getattr(svc, "pre_execv_cleanup", None) or ())
    except TypeError:                                  # a non-iterable attribute must not block the execv
        cleanup = []
    for fn in cleanup:
        # helpers, arenas and anything else atexit would have closed: execv does not run atexit handlers
        try:
            fn()
        except Exception as e:                                          # noqa: BLE001
            log(f"[router-swap] a cleanup step failed (continuing): {e}")
    stats_mod = getattr(svc, "stats", None)                  # serve/stats_history.py, wired by _main only (test fakes
    if stats_mod is not None:                                # never have it): the switch timeline, committed here
        try:
            stats_mod.record_switch(str(getattr(svc, "model", "") or ""), str(ctx["mid"]))
        except Exception:                                    # noqa: BLE001 - history is a nicety, the swap is the point
            pass
    log(f"[router-swap] re-executing into {target}: {hooks['python']} {' '.join([hooks['python'], *ctx['argv']])}")
    try:
        # os.execv's argv[0] is the program name: the interpreter first, then the script, then its args
        hooks["execv"](hooks["python"], [hooks["python"], *ctx["argv"]])
    except Exception as e:                                              # noqa: BLE001
        log(f"[router-swap] CRITICAL: the re-exec failed ({e}); exiting - a half-swapped server is worse "
            f"than a down one the parent reports")
        write_marker(folder, hooks, state="failed", model=ctx["mid"], reason=str(e))
        hooks["exit"](1)
    return True


_swap_guard = threading.Lock()


def start_swap(svc, cfg, mid, rows=None, hooks=None, folder=None, timeout=SWAP_DRAIN_TIMEOUT_S):
    """POST /models/load's in-place path (net_pool.model_load calls it for a non-active model): find and
    validate the target's run config, answer 200 {"status": "swapping"} and re-exec into it on a
    background thread. -> (code, body) like every net_pool endpoint:
      200 swapping - 404 unknown id - 409 a swap is already running -
      501 no run config for the model (setup.py has to build it once) - 503 the target cannot start.
    `rows` is the registry's model list (the caller usually has it already); `hooks`, `folder` and
    `timeout` exist for the tests - production passes nothing but svc, cfg and mid."""
    hooks = {**default_hooks(), **(hooks or {})}
    if getattr(svc, "_router_swap", False):
        return 409, {"ok": False, "status": "swapping", "error": {"message":
            "a swap is already in progress - watch /v1/status until the model changes"}}
    if rows is None:
        rows = net_pool.registry(svc, cfg).get("models") or []
    row = next((m for m in rows if m.get("id") == mid), None)
    if row is None:
        return 404, {"ok": False, "error": {"message": f"no model {mid} in the registry (moved or deleted?)"}}
    folder = Path(folder) if folder is not None else config_dir(svc)
    target = find_config_for(row, folder)
    if target is None:
        kind = "--pack" if row.get("family") == "pack" else "--gguf"
        path = row.get("path") or f"<its {kind[2:]}>"
        return 501, {"ok": False, "error": {"message": (
            f"no run config for {row.get('title') or mid} was found in {folder}: set the model up once "
            f"(python3 setup.py --setup {kind} {path}) and the swap will work from then on")}}
    tcfg, reason = validate_target(target)
    if not tcfg:
        return 503, {"ok": False, "error": {"message": f"cannot swap to {row.get('title') or mid}: {reason}"}}
    ctx = {"mid": mid, "title": row.get("title") or mid, "target": target, "folder": folder,
           "argv": build_argv(target), "timeout": timeout}
    with _swap_guard:
        if getattr(svc, "_router_swap", False):
            return 409, {"ok": False, "status": "swapping", "error": {"message":
                "a swap is already in progress - watch /v1/status until the model changes"}}
        svc._router_swap = True

    def run():
        try:
            execute_swap(svc, ctx, hooks)
        except Exception as e:                                      # noqa: BLE001 - last resort: an
            hooks["log"](f"[router-swap] the swap crashed ({e}); undoing the drain, the old model keeps "
                         f"serving - check swap-status.json")
            svc.draining = False
            write_marker(ctx["folder"], hooks, state="aborted", model=ctx["mid"], reason=str(e))
        finally:
            with _swap_guard:
                svc._router_swap = False

    hooks["spawn"](run)
    return 200, {"ok": True, "status": "swapping", "model": mid, "title": ctx["title"],
                 "config": str(target), "model_name": (tcfg or {}).get("model_name", ""),
                 "note": "the server drains, then re-executes into the new model within seconds; poll "
                         "/v1/status until its model equals model_name"}
