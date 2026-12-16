# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/engine_build.py - the Models tab's "engine is not built" notice and its Build button.

A PC whose engine/ folder is missing (deleted, or a fresh clone never set up) cannot run any model, and until
now nothing in the web UI said so.  This module is that notice's backend: GET /engine/status answers whether
the engine is built (engine/BUILD.json plus the engine binary - the same read serve/notices.py's build record
makes), and POST /engine/build runs `setup.py --engine-only --yes` as a wizard build job
(serve/wizard_build.py: one job at a time, its log streamed by GET /wizard/build/log, cancelable through
POST /engine/build/cancel) - the engine compile alone: no model is chosen, downloaded or started, and no
service is touched.  The page polls GET /wizard/build/<job> like the wizard's Build step does.

A model of another shape (a Qwen4-35B-A3B) needs its own text engine, engine-<geometry>/, which --engine-only
does not compile.  POST /models/build-engine {"geometry": …} runs `setup.py --engine-shape <geometry> --yes`
the same way, for the one shape a model's run config names (net_pool.model_shape resolves it from the id).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from serve import wizard_build

ROOT = Path(__file__).resolve().parents[1]


def status(engine: Path | None = None) -> dict:
    """GET /engine/status: whether the engine is built (BUILD.json and the engine binary both there), and
    whether a build job is running right now - one may be, from the wizard's Build step
    (wizard_build.active() names it)."""
    d = Path(engine) if engine is not None else ROOT / "engine"
    exe = "icarus-engine.exe" if sys.platform == "win32" else "icarus-engine"
    built = (d / "BUILD.json").is_file() and (d / exe).is_file()
    version = lic = None
    try:
        rec = json.loads((d / "BUILD.json").read_text(encoding="utf-8"))
        if isinstance(rec, dict):
            version = rec.get("version")
            lic = rec.get("license")
    except (OSError, ValueError):
        pass
    job = wizard_build.active()
    return {"ok": True, "built": built, "engine_dir": str(d), "version": version,
            "license": lic, "building": job is not None, "job": job}


def build_argv() -> list:
    """The compile-only command POST /engine/build runs: setup.py's --engine-only (this PC's checks and the
    engine compile - helper_engine's steps - with no model chosen, downloaded or started, no service touched)."""
    return [sys.executable, str(ROOT / "setup.py"), "--engine-only", "--yes"]


def start(body) -> tuple:
    """POST /engine/build: the engine compile as a build job.  200 {"ok": True, "job": ...}, 409 while another
    build runs (the wizard's or an earlier one here)."""
    return wizard_build.start_build(body if isinstance(body, dict) else {}, {"command": build_argv()})


def shape_argv(geometry: str) -> list:
    """The compile-only command POST /models/build-engine runs for a model of another shape: setup.py's
    --engine-shape <geometry> - that shape's text engine, engine-<geometry>/, with the installed engine's
    compiler.  No model is chosen, downloaded or started, no run config is written, no service is touched."""
    return [sys.executable, str(ROOT / "setup.py"), "--engine-shape", geometry, "--yes"]


def start_shape(body) -> tuple:
    """POST /models/build-engine {"geometry": …} (the shape the route resolved from a model's id through
    net_pool.model_shape): the shape's engine compile as a build job.  200 {"ok": True, "job": …}, 400 without
    a geometry, 409 while another build runs (the wizard's, the global one, or an earlier shape's)."""
    req = body if isinstance(body, dict) else {}
    geo = str(req.get("geometry") or "").strip()
    if not geo:
        return 400, {"ok": False, "error": {"message":
            "send {\"geometry\": …} - the shape of a model whose engine is missing"}}
    return wizard_build.start_build(req, {"command": shape_argv(geo)})
