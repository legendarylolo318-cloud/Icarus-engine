# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/model_adopt.py - the Set up card's "an existing configuration" branch: GET /models/setup/plan
and the adopt / overwrite modes of POST /models/setup.

Switching drives - or rebuilding the checkout somewhere else - leaves a model's run config recording
file paths that no longer exist.  The registry no longer matches it (its row offers "Set up" again)
and setup.py refuses to write a second config under the same name ("a model named … is installed from
other files"), so the model looks unconfigured but cannot be set up.  This module is that edge case's
backend, in three parts:

- plan(row, config_dir): what the card shows before Run setup - the colliding config (the files it
  records and whether they still exist, the context it chose), the engine this model needs (the
  shared engine/ for a plain architecture and for Flash-Next's shape, engine-<geometry>/ for a shaped
  qwen4exp one) and whether it is built, and the context steps the model's trained length allows.
- repair(row, config_path): "use the existing configuration" - the config's paths are brought back to
  this PC in place: the shards and their sizes from the registry, the engine and vision binaries from
  the engine folder, and everything else (tokenizer, conversation folder, skills folder, library
  dirs, custom_args' draft layer) remapped from the old drive's root to the new one - derived from the
  shard paths themselves, so no mount point is hardcoded.  Every tuning choice the config made
  (context, GPUs, sampling, vision settings) is kept.  The old file is kept beside it as
  <name>.json.pre-adopt.
- move_aside(config_path): "overwrite" - the colliding config out of the way
  (<name>.json.replaced-<stamp>, which the xestrata-*.json glob does not pick up) so setup.py can
  write a fresh one under its name.

Neither half runs setup.py and nothing is started or stopped: adopting repairs paths, and a missing
engine is compiled through serve/engine_build.py's own jobs (the card's Build button flows).
"""
from __future__ import annotations

import json
import re
import shlex
import sys
import time
from pathlib import Path

from serve import engine_build, router_swap

ROOT = Path(__file__).resolve().parents[1]   # the repo root, like net_pool's: engine/ lives under it

# setup.py's CONTEXTS: the engine's context steps.  A model only takes the ones up to its trained length.
CONTEXTS = [8192, 32768, 65536, 131072, 196608, 204800, 262144, 393216, 524288]

SHARD_NAME = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")   # setup.py's SHARD_NAME: the -NNNNN-of-MMMMM part
_VISION_EXE = "icarus-vision"
_ENGINE_EXE = "icarus-engine.exe" if sys.platform == "win32" else "icarus-engine"


def model_tag(row) -> str:
    """The config name setup.py gives a model set up from its files: its first shard's name without the
    -NNNNN-of-MMMMM part, slugged the way setup.py's custom_id slugs --name (custom-<slug>).  "" when
    the row records no path or the slug comes out empty."""
    path = str(row.get("path") or "")
    if not path:
        return ""
    name = SHARD_NAME.sub("", Path(path).name)
    if name.lower().endswith(".gguf"):
        name = name[: -len(".gguf")]
    slug = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-.")[:48].strip("-.")
    return "custom-" + slug if slug else ""


def find_existing(row, config_dir) -> Path | None:
    """The run config that collides with `row`: the file setup.py would name for it
    (xestrata-<tag>.json) that exists while the row's current files match no config - the state a moved
    drive leaves behind.  None when the row is already configured (router_swap.find_config_for hits:
    its Run setup is a no-op) or no such file exists."""
    if router_swap.find_config_for(row, config_dir) is not None:
        return None
    tag = model_tag(row)
    if not tag:
        return None
    p = Path(config_dir) / f"xestrata-{tag}.json"
    return p if p.is_file() else None


def engine_dir(geometry: str = "") -> Path:
    """The engine folder a model runs from: the shared engine/ for a plain architecture and for
    Flash-Next's shape (setup.py's build_engine), engine-<geometry>/ for a shaped qwen4exp one."""
    geo = str(geometry or "").strip()
    return ROOT / "engine" if geo in ("", "flash_next") else ROOT / f"engine-{geo}"


def engine_state(geometry: str = "") -> dict:
    """GET engine/status's answer for the folder this model's engine lives in (serve/engine_build.py)."""
    st = engine_build.status(engine_dir(geometry))
    return {"built": bool(st.get("built")), "geometry": str(geometry or "") or None,
            "engine_dir": st.get("engine_dir"), "version": st.get("version")}


def _root_pair(old_shard, new_shard):
    """(old_root, new_root) from the same file's old and new paths: the components the two share at the
    end are the model's place on both drives, so what is left in front of them is each drive's root -
    /mnt/pny/llamaModels/X/… and /mnt/HugeFastServers/llamaModels/X/… give ("/mnt/pny",
    "/mnt/HugeFastServers").  ("", "") when the two do not share a suffix (a re-download elsewhere,
    not a moved drive): nothing can be remapped and repair reports what it cannot bring back."""
    op, np = Path(str(old_shard or "")).parts, Path(str(new_shard or "")).parts
    if not op or not np:
        return "", ""
    k = 0
    while k < min(len(op), len(np)) and op[len(op) - 1 - k] == np[len(np) - 1 - k]:
        k += 1
    if k < 2 or k == min(len(op), len(np)):
        return "", ""          # nothing shared but the root, or one path inside the other
    old_root = Path(*op[: len(op) - k]).as_posix()
    new_root = Path(*np[: len(np) - k]).as_posix()
    return ("", "") if old_root == new_root else (old_root, new_root)


def make_remap(old_root: str, new_root: str):
    """A path -> remapped path function for the drive move: paths under old_root get new_root in front
    of them, the old root alone maps to the new root, everything else is left alone ("" = nothing can
    be remapped)."""
    if not old_root or not new_root:
        return lambda s: ""
    o, n = old_root.rstrip("/") + "/", new_root.rstrip("/") + "/"
    def remap(s):
        s = str(s or "")
        if s.startswith(o):
            return n + s[len(o):]
        return new_root if s == old_root.rstrip("/") else ""
    return remap


def _remap_string(s, old_root: str, new_root: str) -> str:
    """A whole string with the old drive's root in front of any of its paths swapped for the new one
    (custom_args: --mtp /mnt/pny/… becomes --mtp /mnt/HugeFastServers/…)."""
    if not old_root or not new_root:
        return str(s or "")
    return str(s or "").replace(old_root.rstrip("/") + "/", new_root.rstrip("/") + "/")


def _fix(path, remap):
    """(kept, missing_note) for one recorded path: itself when it still exists, its new-drive self when
    the original is gone but that exists, else the original - the caller reports it as missing."""
    s = str(path or "")
    if not s:
        return s, ""
    if Path(s).exists():
        return s, ""
    alt = remap(s)
    if alt and Path(alt).exists():
        return alt, ""
    return s, s


def _config_context(cfg) -> int | None:
    """The context the config chose: args' --max-context, else custom_args' --max-context."""
    args = [str(a) for a in (cfg.get("args") or [])]
    for i, a in enumerate(args):
        if a == "--max-context" and i + 1 < len(args):
            try:
                return int(args[i + 1])
            except ValueError:
                pass
    m = re.search(r"--max-context\s+(\d+)", str(cfg.get("custom_args") or ""))
    return int(m.group(1)) if m else None


def plan(row, config_dir) -> dict:
    """GET /models/setup/plan's answer for one row: the colliding config (if any), the engine this
    model needs and whether it is built, and the context steps the model's trained length allows."""
    cfg_path = find_existing(row, config_dir)
    existing = None
    cfg = {}
    if cfg_path is not None:
        cfg = router_swap.read_config(cfg_path) or {}
        files = [f for f in (cfg.get("custom") or {}).get("files") or [] if isinstance(f, dict)]
        args = [str(a) for a in (cfg.get("args") or [])]
        try:
            written = cfg_path.stat().st_mtime
        except OSError:
            written = None
        existing = {
            "path": str(cfg_path),
            "written": written,
            "files": [str(f.get("path") or "") for f in files],
            "files_missing": sum(1 for f in files if not Path(str(f.get("path") or "")).exists()),
            "context": _config_context(cfg),
            "gpu_pci": cfg.get("gpu_pci"),
            "gpu_helpers": cfg.get("gpu_helpers") or [],
            "vision": isinstance(cfg.get("vision"), dict) and "--vision" in args,
        }
    trained = row.get("context")
    contexts = [c for c in CONTEXTS if isinstance(trained, (int, float)) and c <= trained]
    return {
        "ok": True,
        "id": row.get("id"),
        "title": row.get("title"),
        "family": row.get("family") or "",
        "existing": existing,
        "engine": engine_state(str((cfg.get("custom") or {}).get("geometry") or "")),
        "contexts": contexts,
        "default_context": existing["context"] if existing else None,
    }


def repair(row, config_path) -> dict:
    """"Use the existing configuration" for one row: bring config_path's recorded paths back to this
    PC, in place.  Returns the report net_pool.model_setup answers with: which fields were rewritten,
    which recorded paths could not be brought back, and the state of the engine the config now points
    at.  The old file is kept beside it as <name>.json.pre-adopt; nothing is started or stopped."""
    config_path = Path(config_path)
    cfg = router_swap.read_config(config_path)
    if not isinstance(cfg, dict):
        return {"ok": False, "error": f"could not read {config_path}"}
    repaired: list = []
    missing: list = []

    def note(field, old, new):
        if str(old) != str(new):
            repaired.append({"field": field, "from": str(old), "to": str(new)})

    custom = cfg.get("custom") if isinstance(cfg.get("custom"), dict) else {}
    old_files = [f for f in custom.get("files") or [] if isinstance(f, dict)]
    args = [str(a) for a in (cfg.get("args") or [])]
    old_shard = ""
    for i, a in enumerate(args):
        if a == "--native" and i + 1 < len(args):
            old_shard = str(args[i + 1])
            break
    if not old_shard and old_files:
        old_shard = str(old_files[0].get("path") or "")
    new_shard = str(row.get("path") or "")
    old_root, new_root = _root_pair(old_shard, new_shard)
    remap = make_remap(old_root, new_root)

    # the backup: the config as it was, beside it (a .pre-adopt suffix keeps it out of xestrata-*.json)
    backup = config_path.with_name(config_path.name + ".pre-adopt")
    try:
        backup.write_bytes(config_path.read_bytes())
    except OSError:
        pass    # the repair still goes ahead: the report says what changed either way

    # the engine folder this model runs from (shared engine/ or engine-<geometry>/) and its binaries
    geometry = str(custom.get("geometry") or "")
    edir = engine_dir(geometry)
    new_exe = edir / _ENGINE_EXE
    vis_exe = edir / _VISION_EXE

    # 1. the shards: the registry's, re-stat'ed (the config's own record of them is what went stale)
    files_row = [str(f) for f in (row.get("_files") or ()) if str(f)] or ([new_shard] if new_shard else [])
    new_files = []
    for f in files_row:
        p = Path(f)
        try:
            st = p.stat()
            new_files.append({"path": str(p), "size": st.st_size, "mtime": int(st.st_mtime)})
        except OSError:
            new_files.append({"path": str(p), "size": None, "mtime": None})
            missing.append(str(p))
    if new_files and new_files != old_files:
        note("custom.files", [f.get("path") for f in old_files], [f["path"] for f in new_files])
        custom["files"] = new_files
        cfg["custom"] = custom

    # 2. args' --native: the registry's first shard
    if new_shard:
        for i, a in enumerate(args):
            if a == "--native" and i + 1 < len(args):
                if str(args[i + 1]) != new_shard:
                    note("args.--native", args[i + 1], new_shard)
                    args[i + 1] = new_shard
                break
        cfg["args"] = args

    # 3. custom_args: the old drive's root in front of its paths (the draft layer's, mostly)
    ca = str(cfg.get("custom_args") or "")
    if ca:
        new_ca = _remap_string(ca, old_root, new_root)
        if new_ca != ca:
            note("custom_args", ca, new_ca)
            cfg["custom_args"] = new_ca
        for tok in shlex.split(new_ca):
            if tok.startswith("/") and not Path(tok).exists():
                missing.append(tok)

    # 4. the folders and single files: tokenizer, conversation folder, skills folder - kept when they
    #    still exist, remapped when their new-drive self does, reported when neither exists
    for field in ("tokenizer", "conversation_save", "skills_dir"):
        old = str(cfg.get(field) or "")
        if not old:
            continue
        kept, miss = _fix(old, remap)
        if miss:
            missing.append(miss)
        elif kept != old:
            note(field, old, kept)
            cfg[field] = kept

    # 5. lib_dirs: what the current engine build recorded (engine/BUILD.json) first, then the old
    #    config's own - remapped, and only the ones that still exist (a dead path in the config is the
    #    stale-config disease this repairs; dropping it is what the report is for)
    libs = []
    try:
        rec = json.loads((edir / "BUILD.json").read_text(encoding="utf-8"))
        if isinstance(rec, dict) and isinstance(rec.get("lib_dirs"), list):
            libs = [str(x) for x in rec["lib_dirs"] if str(x) and Path(str(x)).exists()]
    except (OSError, ValueError):
        pass
    for d in cfg.get("lib_dirs") or []:
        kept, miss = _fix(d, remap)
        if miss:
            missing.append(miss)
        elif kept not in libs:
            libs.append(kept)
    old_libs = list(cfg.get("lib_dirs") or [])
    if libs != old_libs:
        note("lib_dirs", old_libs, libs)
        cfg["lib_dirs"] = libs

    # 6. the binaries: always this engine folder's - that is where the build puts them, built or not
    exe = str(cfg.get("exe") or "")
    if exe != str(new_exe):
        note("exe", exe, str(new_exe))
        cfg["exe"] = str(new_exe)

    # 7. the vision block: the row's mmproj when it has one, the remapped one otherwise; the model
    #    shard and the reader binary follow the row and the engine folder
    vis = cfg.get("vision")
    if isinstance(vis, dict):
        mm_old = str(vis.get("mmproj") or "")
        mm_new = str(row.get("mmproj") or "")
        if mm_new and Path(mm_new).exists() and mm_new != mm_old:
            note("vision.mmproj", mm_old, mm_new)
            vis["mmproj"] = mm_new
        elif mm_old:
            kept, miss = _fix(mm_old, remap)
            if miss:
                missing.append(miss)
            elif kept != mm_old:
                note("vision.mmproj", mm_old, kept)
                vis["mmproj"] = kept
        vm_old = str(vis.get("model") or "")
        if new_shard and vm_old != new_shard:
            note("vision.model", vm_old, new_shard)
            vis["model"] = new_shard
        ve_old = str(vis.get("exe") or "")
        if ve_old != str(vis_exe):
            note("vision.exe", ve_old, str(vis_exe))
            vis["exe"] = str(vis_exe)

    # 8. model_gb: re-added from the re-stat'ed shard sizes
    sizes = [f["size"] for f in new_files if isinstance(f.get("size"), int)]
    if sizes:
        gb = round(sum(sizes) / 2 ** 30, 1)
        if cfg.get("model_gb") != gb:
            note("model_gb", cfg.get("model_gb"), gb)
            cfg["model_gb"] = gb

    # 9. the state folder and the log: reported when gone (the engine creates them), never rewritten
    for field in ("cwd", "log"):
        v = str(cfg.get(field) or "")
        if v and not Path(v).exists():
            missing.append(v)

    # write it back atomically: a half-written config is worse than the stale one
    tmp = config_path.with_name(config_path.name + ".adopt-tmp")
    try:
        tmp.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(config_path)
    except OSError as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        return {"ok": False, "error": f"could not write {config_path}: {e}"}
    return {"ok": True, "path": str(config_path), "backup": str(backup),
            "repaired": repaired, "missing": missing, "engine": engine_state(geometry)}


def move_aside(config_path) -> Path:
    """"Overwrite": the colliding config out of the way - <name>.json.replaced-<UTC stamp>, which the
    xestrata-*.json glob does not pick up - so setup.py can write a fresh one under its name.  The old
    file keeps every tuning choice for reading.  Raises OSError when the rename fails."""
    config_path = Path(config_path)
    dest = config_path.with_name(
        config_path.name + ".replaced-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    config_path.rename(dest)
    return dest