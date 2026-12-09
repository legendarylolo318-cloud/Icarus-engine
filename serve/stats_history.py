# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/stats_history.py - the router-level stats history: per-model throughput plus the model-switch timeline.

Router mode swaps models in place (serve/router_swap.py re-execs the server), and any restart - a swap, a
crash, a reboot - resets the in-memory totals (Service.totals, the telemetry's tok/s history).  This module
accumulates what survives all of that on disk: one sample per finished request (its model, prompt and
completion tokens, generation seconds) and one entry per model switch, written atomically to the user's
state folder as stats-history.json (serve/places.py - the same folder as the debug chat log and the VRAM
notes; $XESTRATA_STATS_HISTORY or set_path() redirect it, which is how the tests stay off the real file).

The pieces the server wires (see IMPLEMENTATION_PLAN.md, phase 4 gap 2):
  record_usage(model, prompt_tokens, completion_tokens, seconds)   where a request's totals are settled
  record_switch(from_model, to_model)                               where a swap commits, before the re-exec
  history(hours=24)                                                 GET /stats/history?hours=N (the Monitor tab)
  clear()                                                           start over

Everything degrades: a corrupt or unreadable file loads as empty and is replaced on the next write, a
write that fails is reported as False instead of raising, and no import touches the disk.  Retention is
capped twice over - entries older than RETENTION_S (a week) are pruned, and at most MAX_SAMPLES samples
and MAX_SWITCHES switch entries are kept, newest last - so the file stays small however long the router
runs.  Records are guarded by a lock and re-read when the file changed under us, so the server's request
threads and a swapped-in second process cannot corrupt each other's writes (the write itself is atomic:
temp file + os.replace, the net_pool.save_state pattern).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

from serve import envvars, places

STATE_NAME = "stats-history.json"     # the history file, in the user's state folder
RETENTION_S = 7 * 24 * 3600.0         # a week of history is kept; older entries are pruned on every write
MAX_SAMPLES = 5000                    # newest-first cap on the request samples (a week of a busy router fits)
MAX_SWITCHES = 500                    # newest-first cap on the switch timeline (switches are rare)
MAX_MODEL_LEN = 128                   # a model name longer than this is cut (the file stays sane)
DEFAULT_HOURS = 24.0                  # the window GET /stats/history answers when it is given none

_lock = threading.RLock()             # one writer at a time, across the server's request threads
_path_override: str | Path | None = None   # set_path() injects a file (the tests use a tmp dir)
_doc: dict | None = None              # the in-memory document, loaded lazily
_doc_sig: tuple | None = None         # the file's (mtime_ns, size) when _doc was last loaded or written


# --------------------------------------------------------------------------- the path (injectable)

def state_path() -> Path:
    """The history file: set_path()'s injection wins, then $XESTRATA_STATS_HISTORY, else the user's
    state folder - ~/.local/state/xestrata/stats-history.json on Linux, %LOCALAPPDATA%\\xestrata\\state
    on Windows (serve/places.py, the same folder as everything else Icarus keeps in state)."""
    if _path_override is not None:
        try:
            return Path(_path_override)
        except (TypeError, ValueError):
            pass
    env = envvars.get("STATS_HISTORY")
    if env:
        try:
            return Path(env)
        except (TypeError, ValueError):
            pass
    return places.user_dir("state") / STATE_NAME


def set_path(path) -> None:
    """Point the module at another file (None: back to the default). Tests pass a tmp path; production
    never calls this. Clears the cached document so the next read goes to the new file."""
    global _path_override, _doc, _doc_sig
    _path_override = path
    _doc = None
    _doc_sig = None


# --------------------------------------------------------------------------- coercion (never raises)

def _num(value, default: float = 0.0) -> float:
    """A finite float, or the default: junk in, a sane number out."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _at(at) -> float:
    """An entry's timestamp: `at` when it is a positive epoch second, else now."""
    t = _num(at, -1.0)
    return t if t > 0 else time.time()


def _count(value) -> int:
    """A token count: a non-negative int (rounded), 0 for junk."""
    try:
        n = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def _model(value):
    """A model name as a usable string, or None: blank or oversized names carry nothing, and an
    entry without one cannot be attributed to a model."""
    if value is None:
        return None
    try:
        name = str(value).strip()[:MAX_MODEL_LEN]
    except Exception:                                    # noqa: BLE001 - a broken __str__ must not raise
        return None
    return name or None


# --------------------------------------------------------------------------- the document (load/save)

def _fresh() -> dict:
    return {"v": 1, "samples": [], "switches": []}


def _stat_sig(path: Path):
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _sample(entry) -> dict | None:
    """One sample as a well-formed dict, or None when it is not: the file may have been written by an
    older version, truncated by a power loss or hand-edited, and a bad row must not poison the rest."""
    if not isinstance(entry, dict):
        return None
    model = _model(entry.get("model"))
    if not model:
        return None
    t = _num(entry.get("at"), -1.0)
    if t <= 0:
        return None
    return {"at": t, "model": model,
            "prompt_tokens": _count(entry.get("prompt_tokens")),
            "completion_tokens": _count(entry.get("completion_tokens")),
            "seconds": max(0.0, _num(entry.get("seconds"), 0.0))}


def _switch(entry) -> dict | None:
    """One switch-timeline entry as a well-formed dict, or None: `to` names the model that came up,
    `from` is None for the first load of a router shell that had no model."""
    if not isinstance(entry, dict):
        return None
    to = _model(entry.get("to"))
    if not to:
        return None
    t = _num(entry.get("at"), -1.0)
    if t <= 0:
        return None
    return {"at": t, "from": _model(entry.get("from")), "to": to}


def _load(path: Path) -> dict:
    """The document on disk, sanitized - or a fresh one when the file is missing, unreadable, not JSON
    or not this version's shape. Never raises: a corrupt file degrades to empty history."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _fresh()
    if not isinstance(raw, dict) or raw.get("v") != 1:
        return _fresh()
    doc = _fresh()
    samples = raw.get("samples")
    switches = raw.get("switches")
    doc["samples"] = [s for s in (_sample(x) for x in samples if isinstance(samples, list)) if s]
    doc["switches"] = [s for s in (_switch(x) for x in switches if isinstance(switches, list)) if s]
    return doc


def _prune(doc: dict, now: float) -> None:
    """Drop what retention does not keep: entries older than a week, then the oldest beyond the caps
    (newest last in the file, so the tail is what is cut)."""
    cutoff = now - RETENTION_S
    doc["samples"] = [s for s in doc["samples"] if s["at"] >= cutoff][-MAX_SAMPLES:]
    doc["switches"] = [s for s in doc["switches"] if s["at"] >= cutoff][-MAX_SWITCHES:]


def _save(path: Path, doc: dict) -> bool:
    """Write the document atomically at 0600 (net_pool.save_state's pattern, with a pid-suffixed temp
    name so two processes never write through one another's temp file). False when it could not be
    written - the callers degrade, they never raise."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        return True
    except (OSError, ValueError):
        return False


def _document(path: Path) -> dict:
    """The in-memory document, reloaded when the file changed under us (another process recorded
    while this one was away - a router swap re-execs, and a second server may share the file)."""
    global _doc, _doc_sig
    sig = _stat_sig(path)
    if _doc is None or sig != _doc_sig:
        _doc = _load(path)
        _doc_sig = sig
    return _doc


def _record(kind: str, entry: dict) -> bool:
    """Append one entry to the document on disk and write it back. Under the lock, and re-read from
    disk first when the file moved, so concurrent recorders append instead of overwriting each other."""
    path = state_path()
    with _lock:
        doc = _document(path)
        doc[kind].append(entry)
        _prune(doc, entry["at"])
        if not _save(path, doc):
            return False
        global _doc_sig
        _doc_sig = _stat_sig(path)
        return True


# --------------------------------------------------------------------------- the public calls

def record_usage(model, prompt_tokens, completion_tokens, seconds, at=None) -> bool:
    """One finished request: which model served it, how many tokens it read and wrote, and how many
    seconds the generation took. `at` is the epoch second it finished (None: now). True when the
    sample is on disk; False when it could not be recorded - the request path must never see a raise."""
    name = _model(model)
    if not name:
        return False
    return _record("samples", {"at": _at(at), "model": name,
                               "prompt_tokens": _count(prompt_tokens),
                               "completion_tokens": _count(completion_tokens),
                               "seconds": max(0.0, _num(seconds, 0.0))})


def record_switch(from_model, to_model, at=None) -> bool:
    """One model switch on the timeline: the model that served before (`from_model`, None for the
    first load of a router shell) and the one that comes up. Wire it where the swap commits, before
    the re-exec - the new process reads this file, it does not inherit memory."""
    to = _model(to_model)
    if not to:
        return False
    return _record("switches", {"at": _at(at), "from": _model(from_model), "to": to})


def history(hours: float = DEFAULT_HOURS) -> dict:
    """What GET /stats/history answers: {"hours", "since", "now", "retention_s", "samples",
    "switches", "totals"}. samples and switches hold the entries of the last `hours`, oldest first;
    totals is per model over the same window - requests, prompt and completion tokens, seconds, and
    the token-weighted tok/s (completion tokens over generation seconds, the run-average's formula).
    `hours` is clamped to the retention (a window past a week cannot be answered). Never raises:
    anything unexpected comes back as an empty window."""
    try:
        h = _num(hours, DEFAULT_HOURS)
    except (TypeError, ValueError):
        h = DEFAULT_HOURS
    if h <= 0:
        h = DEFAULT_HOURS
    h = min(h, RETENTION_S / 3600.0)
    now = time.time()
    since = now - h * 3600.0
    try:
        doc = _document(state_path())
        samples = sorted((s for s in doc["samples"] if s["at"] >= since), key=lambda s: s["at"])
        switches = sorted((s for s in doc["switches"] if s["at"] >= since), key=lambda s: s["at"])
    except Exception:                                          # noqa: BLE001 - the endpoint degrades
        samples, switches = [], []
    totals: dict = {}
    for s in samples:
        t = totals.setdefault(s["model"], {"requests": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "seconds": 0.0})
        t["requests"] += 1
        t["prompt_tokens"] += s["prompt_tokens"]
        t["completion_tokens"] += s["completion_tokens"]
        t["seconds"] += s["seconds"]
    for t in totals.values():
        t["seconds"] = round(t["seconds"], 3)
        t["tok_s"] = round(t["completion_tokens"] / t["seconds"], 2) if t["seconds"] > 0 else None
    return {"hours": h, "since": since, "now": now, "retention_s": RETENTION_S,
            "samples": samples, "switches": switches, "totals": totals}


def clear() -> bool:
    """Throw the history away and write the empty document over the file. True when it was written."""
    path = state_path()
    with _lock:
        global _doc, _doc_sig
        _doc = _fresh()
        ok = _save(path, _doc)
        _doc_sig = _stat_sig(path)
        return ok