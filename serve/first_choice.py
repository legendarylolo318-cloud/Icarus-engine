# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/first_choice.py - the first-run "existing configuration?" decision (serve/web/first-choice.js).

A copy of Icarus with no configuration of its own but an earlier install's on this PC used to adopt it silently:
setup.py set the copy up like the last one - engine compile and model prep included - before the server ever
answered a request.  This module is the gate's state: a decision file in the config folder
(~/.config/xestrata/first-choice.json) that setup.py reads at start and the web UI's first-choice window writes
through POST /first-choice/choice.  One file, two states:

  {"pending": {...} | null, "decision": {"choice": "existing"|"fresh", "at": ...} | null}

- pending: setup.py found an earlier install's configuration (previous_config) and this copy has none - it
  wrote the marker (the earlier config's path, the model it names and the answers to set up again with) and
  came up as the router shell instead of adopting.  The window asks "use existing configuration" or "start
  fresh"; nothing is built or installed until then.
- decision: the user answered.  "existing": setup.py adopts as before on the next start, and this server runs
  the same setup as a build job right away (adoption_argv - setup.py --setup --yes --no-start with the earlier
  config's answers; the router shell holds the port, the page loads the model once the job is done).  "fresh":
  setup.py leaves the earlier install untouched and the wizard sets this copy up new.  Either way the earlier
  install's files are never moved or deleted.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from serve import places

ROOT = Path(__file__).resolve().parents[1]
FILE_NAME = "first-choice.json"
CHOICES = ("existing", "fresh")
# the KV formats a run config stores (choices_from_config's whitelist, setup.py)
KV_FORMATS = ("int8", "q4_0", "k8v4", "tcq4", "tcq5")


def _conf(conf: Path | None = None) -> Path:
    return Path(conf) if conf is not None else places.user_dir("config")


def _file(conf: Path | None = None) -> Path:
    return _conf(conf) / FILE_NAME


def read(conf: Path | None = None) -> dict:
    """The decision file's contents, or {} - a missing or broken file reads as "nothing decided yet"."""
    try:
        d = json.loads(_file(conf).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _model_config(path: Path) -> bool:
    """Whether *path* is a readable Icarus run config (setup.py's model_config rule)."""
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        return isinstance(cfg, dict) and bool(cfg.get("exe")) and isinstance(cfg.get("args"), list)
    except (OSError, ValueError):
        return False


def _has_model_config(folder: Path) -> bool:
    """Look for a model config without importing setup.py or touching the live engine."""
    try:
        files = Path(folder).glob("xestrata-*.json")
        return any(_model_config(p) for p in files if not p.name.endswith(".shared-settings.json"))
    except OSError:
        return False


def state(conf: Path | None = None, config_dir: Path | None = None) -> dict:
    """GET /first-choice: the decision window and whether this server still needs first setup.

    A valid run config is persistent server-side install state.  A decision also suppresses auto-open:
    the existing/fresh window, rather than a new browser client, owns that setup flow.
    """
    d = read(conf)
    decision = d.get("decision") if isinstance(d.get("decision"), dict) else None
    marker = d.get("pending") if isinstance(d.get("pending"), dict) else None
    folder = Path(config_dir) if config_dir is not None else _conf(conf)
    return {"ok": True,
            "pending": decision is None and marker is not None,
            "decision": decision, "previous": marker,
            "setup_required": decision is None and not _has_model_config(folder)}


def decide(choice, conf: Path | None = None) -> tuple[int, dict]:
    """POST /first-choice/choice {"choice": ...}: record the decision.  400 on anything but existing/fresh,
    500 when the config folder cannot be written (the window then keeps the question up)."""
    choice = str(choice or "").strip().lower()
    if choice not in CHOICES:
        why = 'send {"choice": "existing" or "fresh"}'
        return 400, {"ok": False, "error": why, "message": why}
    path = _file(conf)
    try:
        d = read(conf)
        d["decision"] = {"choice": choice, "at": time.time()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        why = f"the decision could not be saved ({e.strerror or e})"
        return 500, {"ok": False, "error": why, "message": why}
    return 200, {"ok": True, "choice": choice}


def adoption_argv(conf: Path | None = None) -> list | None:
    """The setup.py command that sets this copy up like the earlier install (the pending marker's answers), or
    None when there is no pending adoption.  --no-start: the router shell holds the port while the job runs;
    the page loads the model through POST /models/load once the job is done."""
    marker = read(conf).get("pending")
    if not isinstance(marker, dict):
        return None
    argv = [sys.executable, str(ROOT / "setup.py"), "--setup", "--yes", "--no-start"]
    files = marker.get("files")
    if isinstance(files, list) and files and files[0]:
        argv += ["--gguf", str(files[0])]        # a model of the user's own files: its first shard
    else:
        family, model = marker.get("family"), marker.get("model")
        if not family or not model:
            return None
        argv += ["--family", str(family), "--model", str(model)]
    ctx = marker.get("context")
    try:
        if ctx is not None and int(ctx) > 0:
            argv += ["--context", str(int(ctx))]
    except (TypeError, ValueError):
        pass
    kv = marker.get("kv")
    if kv in KV_FORMATS:
        argv += ["--kv", str(kv)]
    vis = marker.get("vision")
    if vis in ("gpu", "cpu", "none"):
        argv += ["--vision", str(vis)]
    return argv
