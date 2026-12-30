# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/net_pool.py - the Models view's model registry and install jobs (phase 1 of the endpoint plan).

GET /models/registry lists every model this PC can start: the GGUF files and XeStrata packs under the scan roots
(the user's data folder, the folders past installs registered, and the running config's own model folder), each
as one row - its shards grouped, its quant and context read from the files themselves, and whether it fits the
machine's free RAM plus the engine card's free VRAM.  POST /models/install registers a local GGUF (or downloads
a Hugging Face repository) as a job the page polls; POST /models/load brings a listed model up, delegating to
the run config's `model_switcher` when one is set - without one, the swap is answered with the setup.py start
that would perform it, because the run config is built by setup and this server holds the port (setup's
attach_running refuses a second server on a busy one).  POST /models/setup closes that loop: it runs setup.py
itself (--setup --gguf --yes --no-start --json) as a polled job, so a model the UI lists can be set up
and then loaded without the terminal.  POST /models/install/cancel stops an in-flight install or
setup job: the record goes "cancelling" -> "cancelled", a setup's setup.py process is killed and a
Hugging Face download's thread stops at its next check.  The pool's persistent state (registered folders,
install jobs) lives in the user's config folder as net_pool.json (0600, written atomically), next to the model
configs (serve/places.py).  Phases 2 and 3 add helper pairing and discovery to this module.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from serve import places

STATE_NAME = "net_pool.json"          # the pool's state file, in the user's config folder
_CACHE_TTL_S = 20.0                   # a registry scan is reused this long (the page polls every 5 s)
_MAX_FILES = 4000                     # GGUF files per scan root before it is cut short
_MAX_DEPTH = 5                        # folder levels a scan walks below its root
_MAX_JOBS = 20                        # install jobs kept in the state file
SETUP_TIMEOUT_S = 1800.0              # a setup.py run SILENT this long is killed (a hung probe must not pin the guard;
                                      # a first setup compiles the engine for 20-40 minutes, so a busy run is never cut)
_BUILD_STEP = re.compile(r"\[(\d+)/(\d+)\] ")  # ninja's step line, which a setup job shows while the engine compiles
_SETUP_LOG_MAX = 40                   # setup lines kept on the job record (the page shows the last one; the file keeps the tail)
ROOT = Path(__file__).resolve().parents[1]   # the repo root: setup.py and serve/ live under it

_SHARD = re.compile(r"^(?P<stem>.*)-(?P<i>\d{5})-of-(?P<n>\d{5})(?P<ext>\.gguf)$", re.IGNORECASE)
_SHARD_TAIL = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_QUANT = re.compile(r"\b((?:UD-)?(?:IQ\d+_[A-Za-z0-9]+|Q\d+(?:_[A-Za-z0-9]+)*|BF16|F16|F32))\b")
_SKIP_DIRS = {"node_modules", "__pycache__", ".cache", ".git", "site-packages", "third_party"}
_SKIP_PREFIX = ("mmproj", "mtp-", "draft-", "tokenizer", "projector_", "ggml-vocab-")
_SKIP_SUFFIX = (".part", ".tmp", ".incomplete", ".download", ".crdownload")
_PACK_FILES = ("dense.bin", "native_experts.txt", "experts.v2.bin")
_VISION_ARCHES = frozenset({"qwen35", "qwen35moe", "sensenova_loop", "nemochonk", "qwen4exp", "qwen38"})
_VISION_EXE = "icarus-vision.exe" if os.name == "nt" else "icarus-vision"

_state_lock = threading.Lock()
_jobs_lock = threading.Lock()
_JOBS: dict = {}                                        # this process's live install-job records
_CANCELLED: dict = {}                                   # jid -> Event, set the moment the user cancels the job
_STOPPERS: dict = {}                                    # jid -> the callable that stops the job's work right now
_cache: dict = {"at": 0.0, "sig": None, "rows": None, "active": None}
_cache_lock = threading.Lock()


# --------------------------------------------------------------------------- state (net_pool.json)

def state_path() -> Path:
    return places.user_dir("config") / STATE_NAME


def load_state() -> dict:
    """The pool's state, or a fresh one when the file is missing or unreadable (never raises)."""
    try:
        st = json.loads(state_path().read_text(encoding="utf-8"))
        if isinstance(st, dict) and st.get("v") == 1:
            st.setdefault("dirs", [])
            st.setdefault("installed", [])
            st.setdefault("jobs", {})
            return st
    except (OSError, ValueError):
        pass
    return {"v": 1, "dirs": [], "installed": [], "jobs": {}}


def save_state(st: dict) -> None:
    """Write the state atomically at 0600 (it names the user's folders; a torn write must not lose them)."""
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)


def _settings() -> dict:
    try:
        s = json.loads(places.settings_path().read_text(encoding="utf-8"))
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------- GGUF metadata (headers only)

_GGUF_KIND_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _gguf_str(f, limit=1 << 22):
    n = struct.unpack("<Q", f.read(8))[0]
    if n > limit:
        raise ValueError("a GGUF header string is too long")
    return f.read(n).decode("utf-8", "replace")


def _gguf_skip(f, kind, depth=0):
    """Step over one metadata value of `kind`; strings and arrays are read past, everything else has a size."""
    if depth > 8:
        raise ValueError("a GGUF header nests too deep")
    if kind == 8:
        _gguf_str(f)
        return
    if kind == 9:
        inner, n = struct.unpack("<IQ", f.read(12))
        if n > (1 << 20):
            raise ValueError("a GGUF metadata array is too long")
        for _ in range(n):
            _gguf_skip(f, inner, depth + 1)
        return
    size = _GGUF_KIND_SIZE.get(kind)
    if size is None:
        raise ValueError(f"a GGUF metadata field of type {kind}")
    f.read(size)


def gguf_info(path):
    """What a GGUF's own header says about itself: {"context", "arch", "name"} (any may stay None).

    Only the metadata section is parsed - the tensor infos that follow are never read, so this stays fast on
    big sharded models.  None when the file is not a GGUF, is a version this cannot read, or errors out.
    """
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            version = struct.unpack("<I", f.read(4))[0]
            if version not in (2, 3):
                return None
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
            if n_tensors > (1 << 24) or n_kv > (1 << 20):
                return None
            info: dict = {"context": None, "arch": None, "name": None, "embd": None, "proj_dim": None, "projector": None}
            for _ in range(n_kv):
                key = _gguf_str(f)
                kind = struct.unpack("<I", f.read(4))[0]
                if kind == 8:
                    val = _gguf_str(f)
                    if key == "general.architecture" and not info["arch"]:
                        info["arch"] = val
                    elif key == "general.name" and not info["name"]:
                        info["name"] = val
                    elif key == "clip.projector_type" and not info["projector"]:
                        info["projector"] = val
                elif kind in (4, 5, 10, 11):            # u32, i32, u64, i64
                    raw = f.read(_GGUF_KIND_SIZE[kind])
                    val = struct.unpack({4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[kind], raw)[0]
                    if key.endswith("context_length") and info["context"] is None:
                        info["context"] = int(val)
                    elif key == "clip.vision.projection_dim" and info["proj_dim"] is None:
                        info["proj_dim"] = int(val)
                    elif (key.endswith(".embedding_length") and not key.startswith("clip.")
                          and info["embd"] is None):
                        info["embd"] = int(val)
                else:
                    _gguf_skip(f, kind)
            return info
    except (OSError, ValueError, struct.error):
        return None


def find_mmproj(model_path, arch=None, embd=None) -> str | None:
    """Auto-detect a matching mmproj*.gguf in the model's folder or its parent folder (quant-subfolder layouts
    like <model>/UD-Q4_K_XL/).  Matches clip.vision.projection_dim against the model's embedding_length when
    known so an unrelated model's projection file in a shared parent folder never false-matches."""
    if not model_path:
        return None
    if arch and arch != "pack" and arch not in _VISION_ARCHES:
        return None
    try:
        p = Path(str(model_path))
    except (TypeError, ValueError):
        return None
    base = p.parent if p.is_file() else p
    dirs = [base] if base.parent == base else [base, base.parent]
    for d in dirs:
        try:
            if not d.is_dir():
                continue
            candidates = sorted(d.glob("mmproj*.gguf"))
        except OSError:
            continue
        for f in candidates:
            if not f.is_file():
                continue
            gi = gguf_info(f)
            if not gi or not isinstance(gi.get("proj_dim"), int):
                continue
            if embd is not None and gi["proj_dim"] != embd:
                continue
            return str(f)
    return None


# --------------------------------------------------------------------------- scan roots and walking

def _sibling_configs() -> list:
    """The other models' run configs in the user's config folder - setup.py writes one xestrata-<model>.json
    per model it sets up, so they name the models this PC is meant to be able to run."""
    out = []
    try:
        for p in sorted(places.user_dir("config").glob("xestrata-*.json")):
            try:
                cfg = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    out.append(cfg)
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    return out


def scan_roots(cfg: dict, st: dict) -> list:
    """The folders the registry looks in: the user's data folder, the folders installs registered, and the
    model folders named by the running config and its sibling configs.  Existing dirs only."""
    roots = []

    def add(p):
        if not p:
            return
        try:
            q = Path(str(p)).expanduser().resolve()
        except OSError:
            return
        if q.is_dir() and q not in roots:
            roots.append(q)

    add(_settings().get("data_dir"))
    for d in st.get("dirs", []):
        add(d)
    for source in [cfg] + _sibling_configs():
        args = source.get("args") or []
        for i, a in enumerate(args):
            if a in ("--native", "--ple-gguf", "--pack") and i + 1 < len(args):
                add(Path(str(args[i + 1])).parent)
    return roots


def _depth_below(root_s: str, dirpath: str) -> int:
    rel = dirpath[len(root_s):].strip("/")
    return rel.count("/") + 1 if rel else 0


def _walk_gguf(root: Path):
    """Every .gguf under root (depth-limited; hidden, cache and auxiliary files skipped)."""
    out = []
    root_s = str(root).rstrip("/")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        if _depth_below(root_s, dirpath) >= _MAX_DEPTH:
            dirnames[:] = []
        for name in sorted(filenames):
            low = name.lower()
            if not low.endswith(".gguf") or low.endswith(_SKIP_SUFFIX) or low.startswith(_SKIP_PREFIX):
                continue
            out.append(Path(dirpath) / name)
            if len(out) >= _MAX_FILES:
                return out
    return out


def _is_pack(d: Path) -> bool:
    """A XeStrata pack folder: an index plus the converted weights setup's iq_pack.py wrote."""
    try:
        return (d / "index.txt").is_file() and any((d / m).is_file() for m in _PACK_FILES)
    except OSError:
        return False


def _find_packs(root: Path):
    out = []
    root_s = str(root).rstrip("/")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _SKIP_DIRS and not d.startswith(".")]
        if _depth_below(root_s, dirpath) >= 3:
            dirnames[:] = []
        d = Path(dirpath)
        if _is_pack(d):
            out.append(d)
            dirnames[:] = []                       # a pack's own folders are not packs
    return out


def _group(files):
    """Group GGUF files into models: a shard set (-00001-of-00002) is one model, a lone file is one model."""
    groups = {}
    for p in files:
        m = _SHARD.match(p.name)
        if m:
            key = (str(p.parent), m.group("stem").lower(), m.group("n"))
            stem, n = m.group("stem"), int(m.group("n"))
        else:
            key = (str(p.parent), p.name.lower(), "1")
            stem, n = p.name[:-5], 1
        g = groups.setdefault(key, {"dir": p.parent, "stem": stem, "n": n, "sharded": bool(m),
                                    "files": [], "idx": {}})
        g["files"].append(p)
        if m:
            try:
                g["idx"][int(m.group("i"))] = p
            except ValueError:
                pass
    models = []
    for g in groups.values():
        complete = (not g["sharded"]) or (len(g["idx"]) == g["n"]
                                          and all(i in g["idx"] for i in range(1, g["n"] + 1)))
        size = 0
        for f in g["files"]:
            try:
                size += f.stat().st_size
            except OSError:
                complete = False
        models.append({**g, "complete": complete, "size": size})
    return models


def _shard_paths(native: str):
    """The shard set a --native path belongs to (just the path itself when it is not a shard)."""
    p = Path(native)
    m = _SHARD.match(p.name)
    if not m:
        return [p]
    n = int(m.group("n"))
    return [p.with_name(f"{m.group('stem')}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


# --------------------------------------------------------------------------- row building

def _slug(text) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _dedup_id(base: str, used: set) -> str:
    base = base or "model"
    rid, n = base, 2
    while rid in used:
        rid = f"{base}-{n}"
        n += 1
    used.add(rid)
    return rid


def _quant_of(stem: str, dirname: str) -> str:
    """The quant from the file name, else the folder name (a downloader's output folder is often the quant)."""
    for text in (stem, dirname):
        hits = _QUANT.findall(text or "")
        if hits:
            return max(hits, key=len)
    return ""


def _strip_quant(stem: str, quant: str) -> str:
    t = stem
    if quant:
        t = t.replace(quant, "", 1)
    t = re.sub(r"[-_ ]{2,}", "-", t)
    return re.sub(r"^[-_ ]+|[-_ ]+$", "", t) or stem


def _row_for_gguf(m: dict, used: set) -> dict:
    files = sorted(m["files"], key=lambda p: p.name)
    info = gguf_info(files[0]) if files else None
    info = info or {}
    quant = _quant_of(m["stem"], m["dir"].name)
    title = info.get("name") or _strip_quant(m["stem"], quant) or m["stem"]
    mmproj = find_mmproj(files[0], arch=info.get("arch"), embd=info.get("embd")) if files else None
    return {
        "id": _dedup_id(_slug(title) or _slug(m["stem"]), used),
        "title": title,
        "family": info.get("arch") or "",
        "quant": quant or None,
        "context": info.get("context"),
        "model_gb": round(m["size"] / (1 << 30), 1) if m["size"] else None,
        "experts_gb": None,
        "ram_gb": None,
        "status": "unloaded",
        "fit": {},
        "path": str(files[0]) if files else "",
        "mmproj": mmproj,
        "mmproj_name": Path(mmproj).name if mmproj else None,
        "vision_enabled": None,
        "_files": [str(f) for f in files],
        "_match": m["stem"],
        "_incomplete": m["sharded"] and not m["complete"],
    }


def _row_for_pack(p: Path, used: set) -> dict:
    src = ""
    try:
        sj = json.loads((p / "source.json").read_text(encoding="utf-8"))
        if isinstance(sj, list) and sj and isinstance(sj[0], dict):
            src = str(sj[0].get("name") or "")
    except (OSError, ValueError):
        src = ""
    if not src:
        try:
            head = (p / "index.txt").read_text(encoding="utf-8", errors="replace").splitlines()
            mm = re.search(r"from\s+(\S+?\.gguf)", head[0]) if head else None
            src = mm.group(1) if mm else ""
        except (OSError, IndexError, ValueError):
            src = ""
    stem = src[:-5] if src.lower().endswith(".gguf") else (src or p.name)
    tail = _SHARD_TAIL.search(stem)
    if tail:
        stem = stem[:tail.start()]
    quant = _quant_of(stem, "")
    title = _strip_quant(stem, quant) or p.name
    size, n = 0, 0
    for f in p.rglob("*"):
        n += 1
        if n > 500:
            break
        try:
            if f.is_file():
                size += f.stat().st_size
        except OSError:
            pass
    mmproj = find_mmproj(p, arch="pack")
    return {
        "id": _dedup_id(_slug(p.name), used),
        "title": title,
        "family": "pack",
        "quant": quant or None,
        "context": None,
        "model_gb": round(size / (1 << 30), 1) if size else None,
        "experts_gb": None,
        "ram_gb": None,
        "status": "unloaded",
        "fit": {},
        "path": str(p),
        "mmproj": mmproj,
        "mmproj_name": Path(mmproj).name if mmproj else None,
        "vision_enabled": None,
        "_files": [],
        "_match": p.name,
        "_incomplete": False,
    }


# --------------------------------------------------------------------------- fit, status, active

def _pool():
    """(free RAM GiB, free VRAM GiB on the engine's card) - either None when it could not be read."""
    ram = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                ram = int(line.split()[1]) / (1024 * 1024)      # KiB -> GiB
                break
    except (OSError, ValueError, IndexError):
        pass
    vram = None
    try:
        from serve import telemetry
        mib = telemetry.free_vram_mib()
        if mib:
            vram = mib / 1024.0
    except Exception:
        pass
    return ram, vram


def _loaded(svc) -> bool:
    try:
        return bool(svc.loaded())
    except Exception:
        return False


def _max_context(cfg):
    args = cfg.get("args") or []
    for i, a in enumerate(args):
        if a == "--max-context" and i + 1 < len(args):
            try:
                return int(str(args[i + 1]))
            except ValueError:
                return None
    return None


def _ctx_map(cfgs):
    """path -> the run config's --max-context.  The GGUF header says what the model was trained for; the
    config says what this PC runs it at, and the engine uses the config's number - so a configured model's
    row shows that, and only an unconfigured one falls back to its header.  Keyed by the --native GGUF and
    the --pack folder each config names, which are exactly the paths the rows carry."""
    out = {}
    for cfg in cfgs:
        mc = _max_context(cfg)
        if not mc:
            continue
        args = cfg.get("args") or []
        for i, a in enumerate(args):
            if a in ("--native", "--pack") and i + 1 < len(args):
                out[str(args[i + 1])] = mc
    return out


def _active_id(cfg, rows):
    """The registry row the running config starts, if the scan found it (by GGUF shard set, pack or name)."""
    args = cfg.get("args") or []
    native = pack = None
    for i, a in enumerate(args):
        if a == "--native" and i + 1 < len(args):
            native = str(args[i + 1])
        elif a == "--pack" and i + 1 < len(args):
            pack = str(args[i + 1])
    if native:
        want = {str(Path(p)) for p in _shard_paths(native)}
        if want:
            for row in rows:
                if set(row.get("_files") or ()) == want:
                    return row["id"]
    if pack:
        want = str(Path(pack).name).lower()
        for row in rows:
            if str(row.get("_match") or "").lower() == want:
                return row["id"]
    name = str(cfg.get("model_name") or "").lower()
    if name:
        for row in rows:
            if str(row.get("_match") or "").lower() == name:
                return row["id"]
    return None


def _decorate(row, active, loaded, ram_free, vram_free):
    """The row's status square and Fits cell: the GGUF's bytes against the memory free right now."""
    is_active = row["id"] == active
    if row.get("_incomplete"):
        row["status"] = "unavailable"
    elif is_active and loaded:
        row["status"] = "loaded"
    else:
        row["status"] = "unloaded"
    gb = row.get("model_gb")
    if is_active and loaded:
        row["fit"] = {"fits": True, "why": "running now"}
        return
    if gb is None:
        return
    parts, pool = [], 0.0
    if ram_free is not None:
        pool += ram_free
        parts.append(f"{ram_free:.0f} GB free RAM")
    if vram_free is not None:
        pool += vram_free
        parts.append(f"{vram_free:.0f} GB free VRAM")
    if not parts:
        row["fit"] = {"why": "the machine's free memory could not be read"}
    elif gb <= pool:
        row["fit"] = {"fits": True}
    else:
        row["fit"] = {"fits": False,
                      "why": f"needs about {gb:.0f} GB; {' + '.join(parts)} is {pool:.0f} GB"}


# --------------------------------------------------------------------------- the registry itself

def _scan(svc, cfg, st, roots):
    files, packs, seen = [], [], set()
    for root in roots:
        try:
            for f in _walk_gguf(root):
                k = str(f)
                if k not in seen:
                    seen.add(k)
                    files.append(f)
            for p in _find_packs(root):
                k = str(p)
                if k not in seen:
                    seen.add(k)
                    packs.append(p)
        except OSError:
            continue
    for entry in st.get("installed", []):
        raw = entry.get("gguf") if isinstance(entry, dict) else entry
        if not raw:
            continue
        p = Path(str(raw))
        if p.is_file() and str(p) not in seen:
            seen.add(str(p))
            files.append(p)
    used = set()
    rows = []
    for m in _group(files):
        row = _row_for_gguf(m, used)
        # a control-vector GGUF (general.architecture == "controlvector") steers a model that
        # is loaded; it is not itself loadable - never present it as a model row
        if row.get("family") != "controlvector":
            rows.append(row)
    for p in packs:
        prow = _row_for_pack(p, used)
        # a pack is setup's converted form of its source GGUF: when that GGUF is still on disk
        # the GGUF row is the one to show (a pack-only model, with no GGUF twin, keeps its row)
        if _slug(prow.get("title") or "") and _slug(prow.get("title") or "") in {_slug(r["title"]) for r in rows}:
            continue
        rows.append(prow)
    active = _active_id(cfg, rows)
    ram_free, vram_free = _pool()
    loaded = _loaded(svc)
    for row in rows:
        _decorate(row, active, loaded, ram_free, vram_free)
    _mark_configured(svc, rows)
    ctx = _ctx_map([cfg] + _sibling_configs())
    for row in rows:
        mc = ctx.get(str(row.get("path") or ""))
        if mc:
            row["context"] = mc
    rows.sort(key=lambda r: (r["status"] != "loaded", str(r["title"]).lower()))
    return rows, active


def _mark_configured(svc, rows) -> None:
    """Each row gains `configured`: whether a run config for it already exists (router_swap.find_config_for -
    the same match POST /models/load uses).  A configured row also gains `geometry` (the model's shape, custom.
    geometry - null for the plain and flash_next shapes that share the engine) and `engine_built`: whether the
    engine its config names (cfg["exe"]) is on this PC.  A model of another shape whose engine is missing is what
    POST /models/build-engine compiles.  The Models tab offers Set up only for the rows that lack a config and
    Build engine only for a configured row whose shaped engine is gone; both hide when the check itself failed
    (flags left off the row)."""
    try:
        from serve import router_swap                    # function level: net_pool <-> router_swap, one way
        folder = router_swap.config_dir(svc)
        for row in rows:
            cfg_path = router_swap.find_config_for(row, folder)
            row["configured"] = cfg_path is not None
            row["geometry"] = None
            row["engine_built"] = None          # not applicable until there is a config to name an engine
            if cfg_path is not None:
                cfg = router_swap.read_config(cfg_path)
                custom = cfg.get("custom") if isinstance(cfg.get("custom"), dict) else {}
                row["geometry"] = custom.get("geometry")
                exe = str(cfg.get("exe") or "")
                row["engine_built"] = bool(exe) and Path(exe).exists()
                vis = cfg.get("vision")
                vis_mm = str(vis.get("mmproj") or "") if isinstance(vis, dict) else ""
                row["vision_enabled"] = bool(vis_mm)
                if vis_mm and Path(vis_mm).is_file():
                    row["mmproj"] = vis_mm
                    row["mmproj_name"] = Path(vis_mm).name
    except Exception:                                              # noqa: BLE001 - a registry scan never raises
        pass


def registry(svc, cfg, rescan=False):
    """GET /models/registry: {"models": [row, …], "active": id|null, "dirs": […]} - never raises."""
    st = load_state()
    roots = scan_roots(cfg, st)
    sig = tuple(str(r) for r in roots)
    now = time.time()
    cached = None
    with _cache_lock:
        if (not rescan and _cache["rows"] is not None and _cache["sig"] == sig
                and now - _cache["at"] < _CACHE_TTL_S):
            cached = (_cache["rows"], _cache["active"])
    if cached is not None:
        rows, active = cached
    else:
        rows, active = _scan(svc, cfg, st, roots)
        with _cache_lock:
            _cache.update(at=now, sig=sig, rows=rows, active=active)
    return {"models": rows, "active": active, "dirs": [str(r) for r in roots]}


def run_config(svc) -> dict:
    """The server's run config (the JSON file setup.py wrote and this server started from), or {} when there
    is none or it cannot be read - the registry reads its model arguments and pack from it."""
    p = getattr(svc, "config_path", None)
    if not p:
        return {}
    try:
        cfg = json.loads(Path(str(p)).read_text(encoding="utf-8"))
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------- install jobs

def _new_job(st: dict, source: str, state: str = "downloading") -> str:
    jid = uuid.uuid4().hex[:12]
    rec = {"id": jid, "source": source, "state": state, "progress": 0.0, "gb": None,
           "speed_mbps": None, "error": "", "at": time.time()}
    st.setdefault("jobs", {})[jid] = rec
    with _jobs_lock:
        _JOBS[jid] = rec
    return jid


def _trim_jobs(st: dict) -> None:
    jobs = st.get("jobs") or {}
    if len(jobs) <= _MAX_JOBS:
        return
    for jid in sorted(jobs, key=lambda k: jobs[k].get("at", 0))[:-_MAX_JOBS]:
        jobs.pop(jid, None)
        with _jobs_lock:
            _JOBS.pop(jid, None)


def _set_job(jid: str, force: bool = False, **fields) -> None:
    """Update a job's record in the state file and, when live, in this process's mirror.

    `force` belongs to the cancel path alone: a job that is cancelling or cancelled ignores every
    later write, so a worker thread that finishes (or fails) after the user cancelled can never
    flip the record back to done/error.  Every other caller writes without `force`."""
    with _state_lock:
        st = load_state()
        rec = st.setdefault("jobs", {}).get(jid)
        if rec is None:
            rec = {"id": jid, "source": "", "at": time.time()}
            st["jobs"][jid] = rec
        if not force and rec.get("state") in ("cancelling", "cancelled"):
            return
        rec.update(fields)
        save_state(st)
        with _jobs_lock:
            live = _JOBS.get(jid)
            if live is not None:
                live.update(fields)


def job_view(jid: str):
    """GET /models/install/<id>: {"state", "progress", "gb", "speed_mbps", "error", "message", "source"}
    or None.  `message` is the last thing a setup job said (the page shows it under the job's name)."""
    with _jobs_lock:
        j = _JOBS.get(jid)
        if j is not None:
            return {"state": j.get("state"), "progress": j.get("progress"), "gb": j.get("gb"),
                    "speed_mbps": j.get("speed_mbps"), "error": j.get("error") or "",
                    "message": j.get("message") or "", "source": j.get("source", "")}
    st = load_state()
    j = (st.get("jobs") or {}).get(jid)
    if isinstance(j, dict):
        return {"state": j.get("state"), "progress": j.get("progress"), "gb": j.get("gb"),
                "speed_mbps": j.get("speed_mbps"), "error": j.get("error") or "",
                "message": j.get("message") or "", "source": j.get("source", "")}
    return None


# --------------------------------------------------------------------------- cancelling jobs

def _cancel_event(jid: str) -> threading.Event:
    """The job's cancel flag - set the moment the user cancels, checked by the job's worker thread."""
    with _jobs_lock:
        ev = _CANCELLED.get(jid)
        if ev is None:
            ev = _CANCELLED[jid] = threading.Event()
        return ev


def _cancelled(jid: str) -> bool:
    """True once the user cancelled this job (the worker's stop signal)."""
    with _jobs_lock:
        ev = _CANCELLED.get(jid)
    return bool(ev is not None and ev.is_set())


def _register_stopper(jid: str, fn) -> None:
    """The callable that stops this job's underlying work right now (a setup's proc.kill)."""
    with _jobs_lock:
        _STOPPERS[jid] = fn


def _unregister_stopper(jid: str) -> None:
    with _jobs_lock:
        _STOPPERS.pop(jid, None)


def cancel_job(jid) -> tuple:
    """POST /models/install/cancel {"job": …}: stop an in-flight install or setup job.

    The record goes "cancelling" -> "cancelled": the cancel flag is set for the job's worker (a
    setup's setup.py process is killed through the stopper registered while it runs; an HF download
    stops at its next check - a thread already blocked inside snapshot_download runs to the end of
    the current file, and its late done/error writes are ignored by _set_job's cancel guard), then
    the record is finalised with a clear message.  `jid` may also be the parsed request body, in
    which case its "job" key is used.  Returns (status, body): 200 {"ok": true, "job", "state"},
    400 without a job id, 404 for an unknown job, 409 when the job already finished or was already
    cancelled."""
    if isinstance(jid, dict):
        jid = jid.get("job")
    jid = str(jid or "").strip()
    if not jid:
        return 400, {"ok": False, "error": {"message":
            "send {\"job\": …} - an install or setup job's id"}}
    with _jobs_lock:
        rec = _JOBS.get(jid)
    if rec is None:
        rec = (load_state().get("jobs") or {}).get(jid)
    if not isinstance(rec, dict):
        return 404, {"ok": False, "error": {"message": f"no job {jid} (finished and trimmed?)"}}
    state = str(rec.get("state") or "")
    if state in ("done", "error"):
        return 409, {"ok": False, "error": {"message":
            f"the job already finished ({state}) - there is nothing to cancel"}}
    if state in ("cancelling", "cancelled"):
        return 409, {"ok": False, "error": {"message": "the job is already cancelled"}}
    _cancel_event(jid).set()
    with _jobs_lock:
        stop = _STOPPERS.get(jid)
    if stop is not None:
        try:
            stop()
        except Exception:                                              # noqa: BLE001 - cancelling wins regardless
            pass
    _set_job(jid, force=True, state="cancelling")
    _set_job(jid, force=True, state="cancelled", message="stopped at your request")
    return 200, {"ok": True, "job": jid, "state": "cancelled"}


def _dir_gb(p: Path):
    total = 0
    try:
        for f in p.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                pass
    except OSError:
        return None
    return round(total / (1 << 30), 1) if total else None


def _hf_download(jid: str, repo: str) -> None:
    if _cancelled(jid):                           # cancelled before this thread even started
        return
    try:
        from huggingface_hub import snapshot_download                       # type: ignore
    except ImportError:
        _set_job(jid, state="error",
                 error="huggingface_hub is not installed here - install from a local GGUF path instead")
        return
    try:
        base = Path(_settings().get("data_dir") or places.user_dir("data")) / "models" / \
            ("hf--" + repo.replace("/", "--").replace(":", "--"))
        base.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo, local_dir=str(base),
                          ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.bin", "*.safetensors", "*.onnx"])
        if _cancelled(jid):                       # the user cancelled while the transfer ran: leave it
            return
        with _state_lock:
            st = load_state()
            d = str(base)
            if d not in st["dirs"]:
                st["dirs"].append(d)
            save_state(st)
        _set_job(jid, state="done", progress=100.0, gb=_dir_gb(base))
    except Exception as e:                                                  # noqa: BLE001 - the job reports it
        _set_job(jid, state="error", error=str(e)[:300])


def install(svc, cfg, body):
    """POST /models/install: {"gguf": path} registers a local GGUF's folder; {"hf": "owner/repo"} downloads.
    Returns (status, body); the page then polls GET /models/install/<job>."""
    gguf = str(body.get("gguf") or "").strip()
    hf = str(body.get("hf") or "").strip()
    if not gguf and not hf:
        return 400, {"ok": False, "error": {"message":
            "send {\"gguf\": \"/path/to/model.gguf\"} or {\"hf\": \"owner/repo\"}"}}
    with _state_lock:
        st = load_state()
        if gguf:
            p = Path(gguf).expanduser()
            if p.is_dir():
                return 400, {"ok": False, "error": {"message": f"{p} is a folder - send the .gguf file inside it"}}
            if not p.is_file():
                return 400, {"ok": False, "error": {"message": f"no such GGUF file: {p}"}}
            jid = _new_job(st, f"install {p.name}", "configuring")
            d = str(p.parent)
            if d not in st["dirs"]:
                st["dirs"].append(d)
            inst = [x for x in st.get("installed", [])
                    if (x.get("gguf") if isinstance(x, dict) else x) != str(p)]
            inst.append({"gguf": str(p), "job": jid})
            st["installed"] = inst
            _trim_jobs(st)
            save_state(st)
        else:
            jid = _new_job(st, f"install {hf}", "downloading")
            _trim_jobs(st)
            save_state(st)
    if gguf:
        # a local GGUF is already on disk: registering its folder with the registry is the whole job
        try:
            gb = round(Path(gguf).expanduser().stat().st_size / (1 << 30), 1)
        except OSError:
            gb = None
        _set_job(jid, state="done", progress=100.0, gb=gb)
    else:
        threading.Thread(target=_hf_download, args=(jid, hf), daemon=True).start()
    return 200, {"job": jid, "ok": True}


def wizard_model_dir(svc, cfg, body):
    """POST /wizard/model-dir: the first-run wizard's model step.  {"path": a folder or a .gguf} adds the folder
    to the folders the registry scans (as POST /models/install does for one file) and answers the models found
    there, so the wizard's Build step can set one up through POST /models/setup; {"hf": "owner/repo"} only
    checks the name (the Build step downloads it through POST /models/install)."""
    hf = str(body.get("hf") or "").strip()
    if hf:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", hf):
            return 400, {"ok": False, "error": {"message": f"{hf}: a Hugging Face repo is owner/name"}}
        base = Path(_settings().get("data_dir") or places.user_dir("data")) / "models" / \
            ("hf--" + hf.replace("/", "--").replace(":", "--"))           # where _hf_download puts it
        return 200, {"ok": True, "hf": hf, "path": str(base), "models": []}
    raw = str(body.get("path") or "").strip()
    if not raw:
        return 400, {"ok": False, "error": {"message": "send {\"path\": a model folder} or {\"hf\": \"owner/repo\"}"}}
    p = Path(raw).expanduser()
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        return 400, {"ok": False, "error": {"message": f"no such folder on this PC: {p}"}}
    d = str(p.resolve())
    with _state_lock:
        st = load_state()
        if d not in st["dirs"]:
            st["dirs"].append(d)
            save_state(st)
    reg = registry(svc, cfg, rescan=True)
    inside = [m for m in reg["models"]
              if str(m.get("path") or "") == d or str(m.get("path") or "").startswith(d + os.sep)]
    _mark_configured(svc, inside)
    return 200, {"ok": True, "path": d, "models": [
        {"id": m.get("id"), "title": m.get("title") or m.get("id"), "quant": m.get("quant") or "",
         "gb": m.get("model_gb"), "pack": m.get("family") == "pack", "configured": bool(m.get("configured"))}
        for m in inside if not m.get("_incomplete")]}


# --------------------------------------------------------------------------- load / unload

def model_load(svc, cfg, body):
    """POST /models/load {"id": …}: bring a listed model up.  The active model loads on this server; another
    model is delegated to the run config's `model_switcher` when one is set, and otherwise swapped in place
    by router_swap.start_swap: find the target's run config, validate it before anything is touched, answer
    200 {"status": "swapping"}, then drain, close the engine and os.execv this process into it (the PID
    survives, so the setup.py parent never notices). When the model was never set up through setup.py - and
    only setup.py knows how to build its run config - start_swap still answers 501 naming that command."""
    mid = str(body.get("id") or "").strip()
    if not mid:
        return 400, {"ok": False, "error": {"message":
            "send {\"id\": …} - a model's id from GET /models/registry"}}
    reg = registry(svc, cfg)
    row = next((m for m in reg["models"] if m["id"] == mid), None)
    if row is None:
        return 404, {"ok": False, "error": {"message": f"no model {mid} in the registry (moved or deleted?)"}}
    if reg["active"] == mid:
        try:
            if _loaded(svc):
                return 200, {"ok": True, "status": "loaded", "note": "already loaded"}
            svc.load()
            return 200, {"ok": True, "status": "loaded"}
        except Exception as e:                                              # noqa: BLE001 - GpuBusy & co.
            return 503, {"ok": False, "error": {"type": "server_error", "message": str(e)}}
    url = getattr(svc, "switcher", None)
    if url:
        # the host performs the swap (it stops this server and starts the other model on this port)
        try:
            req = urllib.request.Request(str(url), json.dumps({"mode": mid}).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                res = json.load(r)
            return 200, {"ok": True, "status": "switching", "switcher": res.get("result", res)}
        except (OSError, ValueError) as e:
            return 502, {"ok": False, "error": {"message": f"the model switcher did not answer ({e})"}}
    # no switcher configured: swap in place (router-mode step 1). router_swap finds the target's run
    # config and validates it BEFORE anything is touched - a bad target answers 503 while the old model
    # still serves; a model setup.py never built a config for still gets the 501 naming that command.
    from serve import router_swap                      # function level: net_pool <-> router_swap, one way
    return router_swap.start_swap(svc, cfg, mid, rows=reg["models"])


def model_unload(svc):
    """POST /models/unload: give the GPU back now (between requests), like the existing /unload route."""
    try:
        r = svc.unload()
    except Exception as e:                                                  # noqa: BLE001 - EngineStuck & co.
        return 503, {"ok": False, "error": {"type": "server_error", "message": str(e)}}
    if r == "busy":
        return 409, {"ok": False, "error": {"message":
            "a request is running or waiting - the model stays loaded; try again in a moment"}}
    return 200, {"ok": True, "status": r}


# --------------------------------------------------------------------------- setup jobs (build a run config from the UI)

def _setup_hooks() -> dict:
    """The real world for one setup job.  Tests replace any entry (see tools/test_model_setup.py)."""
    return {
        "python": sys.executable,
        "cwd": str(ROOT),
        "spawn": lambda fn: threading.Thread(target=fn, daemon=True).start(),
        "popen": lambda argv, cwd: subprocess.Popen(
            argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1),
        "timer": lambda secs, fn: threading.Timer(secs, fn),
    }


def _invalidate_registry_cache() -> None:
    """A setup job finished: the next registry GET must rescan, so the row's `configured` flips at once."""
    with _cache_lock:
        _cache["at"] = 0.0


def _run_setup(jid: str, argv: list, hooks: dict) -> None:
    """Run one `setup.py --setup … --json` job to the end and fold its event lines into the job record:
    step/ok/warn/say texts become `message`, a fail event's text becomes `error`, and the last lines stay
    in the job's `log` (state file) for after-the-fact reading.  Exit 0 -> done, and the registry cache is
    dropped so the row's `configured` flips on the next poll.  Anything else - including a kill after
    SETUP_TIMEOUT_S - -> error.  Never raises: the job reports its own failure."""
    if _cancelled(jid):                           # cancelled before setup.py even started
        return
    try:
        proc = hooks["popen"](argv, hooks["cwd"])
    except OSError as e:
        _set_job(jid, state="error", error=f"cannot start setup.py: {e}"[:300])
        return

    killed = {"flag": False}

    def _kill():
        killed["flag"] = True
        try:
            proc.kill()
        except OSError:
            pass

    _register_stopper(jid, _kill)                 # the cancel path stops this setup.py the same way
    timeout = hooks.get("timeout", SETUP_TIMEOUT_S)

    def _arm():                                   # the guard counts silence, restarted by every line setup.py says
        t = hooks["timer"](timeout, _kill)
        t.daemon = True
        t.start()
        return t
    timer = _arm()

    log, last, fail_text, code = [], "", "", None
    try:
        for raw in proc.stdout:
            line = str(raw).strip()
            if not line:
                continue
            log.append(line[-400:])
            del log[:-_SETUP_LOG_MAX]
            timer.cancel()
            timer = _arm()
            try:
                ev = json.loads(line)
            except ValueError:
                continue                       # not JSON: setup.py chatter, keep it in the log only
            if not isinstance(ev, dict):
                continue
            kind = ev.get("type")
            text = str(ev.get("text") or "").strip()
            if kind == "progress":                    # {"type": "progress", "what", "done", "total"}
                what = str(ev.get("what") or "").strip()
                total = ev.get("total")
                text = f"{what} ({ev.get('done')}/{total})" if total else what
            elif kind == "ask":                       # only without --yes; answered by default there
                text = str(ev.get("question") or "").strip()
            elif kind == "log":                       # a program's own line: only a build's [n/total] counts
                m = _BUILD_STEP.match(text)
                if not m:
                    continue
                _set_job(jid, progress=round(100.0 * int(m.group(1)) / max(1, int(m.group(2))), 1))
                kind = "progress"
            if kind == "fail":
                fail_text = text or fail_text
            elif kind in ("step", "ok", "warn", "say", "progress", "ask") and text and text != last:
                last = text
                _set_job(jid, message=text[:200])
        code = proc.wait()
    except Exception as e:                                                  # noqa: BLE001 - the job reports it
        fail_text = fail_text or str(e)[:300]
    finally:
        _unregister_stopper(jid)
        timer.cancel()

    tail = log[-_SETUP_LOG_MAX:]
    if code == 0:
        _set_job(jid, state="done", progress=100.0, message=(last or "done")[:300], log=tail)
        _invalidate_registry_cache()
    else:
        why = (f"setup.py did not finish: it said nothing for {int(timeout) // 60} minutes "
               "and was stopped") if killed["flag"] else (fail_text or last or f"setup.py exited with {code}")
        _set_job(jid, state="error", error=why[:300], log=tail)


def model_shape(svc, cfg, mid):
    """The shape POST /models/build-engine compiles for a model id: its run config's custom.geometry.
    -> (geometry, None) when the model has a config naming a shape of its own, else (None, reason): the model is
    unknown, has no run config (Set up builds one, engine included), or names no shape (the shared engine the
    Models tab's Build button already covers)."""
    from serve import router_swap                    # function level: net_pool <-> router_swap, one way
    reg = registry(svc, cfg)
    row = next((m for m in reg["models"] if m.get("id") == mid), None)
    if row is None:
        return None, f"no model {mid} in the registry (moved or deleted?)"
    cfg_path = router_swap.find_config_for(row, router_swap.config_dir(svc))
    if cfg_path is None:
        return None, f"{row.get('title') or mid} has no run config yet - Set up builds one, engine included"
    custom = router_swap.read_config(cfg_path).get("custom")
    geo = custom.get("geometry") if isinstance(custom, dict) else None
    if not geo or geo == "flash_next":
        return None, f"{row.get('title') or mid} uses the shared engine, which the Models tab builds on its own"
    return geo, None


def model_setup(svc, cfg, body, hooks=None):
    """POST /models/setup {"id": …, "mode"?, "context"?, "vision"?}: build a listed model's run config
    once, through setup.py itself (--setup --gguf <its first shard or its folder> --yes --no-start
    --json), as a job the page polls at GET /models/install/<id>.  The config is what lets POST
    /models/load swap into the model instead of answering the 501 that names setup.py; --no-start keeps
    setup.py off the port this server holds, so nothing is loaded or stopped here - the user loads the
    model afterwards from the table.  Idempotent: a model that already has a config answers 200
    {"status": "configured"} without running anything.  One setup runs at a time (setup.py writes the
    same config folder).  `hooks` replaces the pieces of the real world (tools/test_model_setup.py
    drives a fake setup.py through it).

    mode "adopt" is the moved-drive edge case (serve/model_adopt.py): an existing config for this model
    whose recorded files are gone - its paths are repaired in place (shards from the registry, engine
    and vision binaries from the engine folder, everything else remapped from the old drive's root), no
    setup job runs, and a missing engine is compiled through engine_build's jobs instead.  mode
    "overwrite" moves a colliding config aside (<name>.json.replaced-<stamp>) and runs setup.py fresh
    with the body's "context" (an int, passed as --context) and "vision".  Without a mode, a colliding
    config answers 409 naming the two choices - nothing is overwritten without the user's choice."""
    mid = str(body.get("id") or "").strip()
    if not mid:
        return 400, {"ok": False, "error": {"message":
            "send {\"id\": …} - a model's id from GET /models/registry"}}
    from serve import router_swap                    # function level: net_pool <-> router_swap, one way
    reg = registry(svc, cfg)
    row = next((m for m in reg["models"] if m.get("id") == mid), None)
    if row is None:
        return 404, {"ok": False, "error": {"message": f"no model {mid} in the registry (moved or deleted?)"}}
    if router_swap.find_config_for(row, router_swap.config_dir(svc)) is not None:
        return 200, {"ok": True, "status": "configured",
                     "note": f"{row.get('title') or mid} already has a run config - load it any time"}
    path = str(row.get("path") or "")
    if not path or not Path(path).exists():
        return 409, {"ok": False, "error": {"message":
            f"{row.get('title') or mid}: its files are not on this PC anymore ({path or 'no path recorded'}) - "
            "install it again first"}}
    from serve import model_adopt                    # function level: the same one-way rule as router_swap
    collides = model_adopt.find_existing(row, router_swap.config_dir(svc))
    mode = str(body.get("mode") or "").strip()
    if mode not in ("", "adopt", "overwrite"):
        return 400, {"ok": False, "error": {"message":
            'unknown "mode": send "adopt" (repair the existing configuration in place) or '
            '"overwrite" (move it aside and run setup.py fresh)'}}
    with _jobs_lock:
        busy = next((j for j in _JOBS.values() if j.get("state") == "setting"), None)
    if mode == "adopt":
        # no setup job and no busy guard: adopting repairs paths, it does not run setup.py
        return _adopt(row, collides, busy)
    if collides is not None and mode != "overwrite":
        return 409, {"ok": False, "error": {"message":
            f"a configuration for {row.get('title') or mid} already exists ({collides}) but the files it "
            "records are no longer there - send {\"mode\": \"adopt\"} to repair it in place or "
            "{\"mode\": \"overwrite\"} to run setup.py fresh"}, "existing": str(collides)}
    if busy is not None:
        return 409, {"ok": False, "error": {"message":
            f"a setup is already running ({busy.get('source') or 'another model'}) - wait for it to finish"}}
    moved = None
    if mode == "overwrite" and collides is not None:
        try:
            moved = model_adopt.move_aside(collides)
        except OSError as e:
            return 500, {"ok": False, "error": {"message":
                f"could not move the old configuration aside: {e}"}}

    hooks = {**_setup_hooks(), **(hooks or {})}
    with _state_lock:
        st = load_state()
        jid = _new_job(st, str(row.get("title") or mid), "setting")
        _trim_jobs(st)
        save_state(st)
    # always --gguf: setup.py takes the model's first shard file or its folder (a pack IS a folder).
    # (setup.py has no --pack flag; router_swap's 501 text suggesting one predates this endpoint.)
    argv = [hooks["python"], str(ROOT / "setup.py"), "--setup", "--gguf", path, "--yes", "--no-start", "--json"]
    vis = body.get("vision")
    if vis is False:
        argv += ["--vision", "no"]
    elif vis is True:
        # setup.py's --vision choices are yes/no/none/gpu/cpu - there is no "auto"; "yes" is the
        # auto choice: the reader for this card (the GPU from 24 GB of VRAM, the CPU under it).
        argv += ["--vision", "yes"]
    ctx = body.get("context")
    if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
        # the card's context choice (GET /models/setup/plan lists the steps the model's trained length
        # allows); setup.py validates it against the trained length either way
        argv += ["--context", str(ctx)]
    elif isinstance(ctx, str) and ctx.strip().isdigit():
        argv += ["--context", str(int(ctx.strip()))]
    hooks["spawn"](lambda: _run_setup(jid, argv, hooks))
    return 200, {"ok": True, "job": jid, "id": mid,
                 **({"moved_aside": str(moved)} if moved else {})}


def _adopt(row, collides, busy):
    """mode "adopt" for model_setup: repair the colliding config's paths in place
    (serve/model_adopt.py), drop the registry cache so the row's `configured` flips on the next poll,
    and - when the engine this model needs is not built and no setup is running - start its compile as
    a build job (engine_build's own; a setup compiles the engine too, so two at once is not safe).
    Never starts a setup job."""
    if collides is None:
        return 409, {"ok": False, "error": {"message":
            "this model has no existing configuration to adopt - it was never set up on this PC"}}
    from serve import engine_build, model_adopt      # function level: the one-way import rule
    try:
        report = model_adopt.repair(row, collides)
    except OSError as e:
        return 500, {"ok": False, "error": {"message": f"could not repair the configuration: {e}"}}
    if not report.get("ok"):
        return 500, {"ok": False, "error": {"message": str(report.get("error") or "repair failed")}}
    _invalidate_registry_cache()
    eng = report.get("engine") or {}
    build_job = None
    if not eng.get("built") and busy is None:
        geo = eng.get("geometry")
        try:
            code, obj = (engine_build.start_shape({"geometry": geo}) if geo else engine_build.start({}))
        except Exception:                                                    # noqa: BLE001 - the repair stands
            code, obj = 500, {}
        if code == 200:
            build_job = obj.get("job")
    return 200, {"ok": True, "status": "adopted", "id": row.get("id"), "path": report.get("path"),
                 "repaired": report.get("repaired") or [], "missing": report.get("missing") or [],
                 "engine": eng, "build_job": build_job}


def setup_plan(svc, cfg, mid):
    """GET /models/setup/plan ?id=…: what the Set up card shows before Run setup - an existing
    configuration for this model and whether its recorded files still exist, the engine the model needs
    and whether it is built, and the context steps the model's trained length allows.
    serve/model_adopt.py does the work; a card served by an older server (no such route) keeps its
    plain form and Run setup works as it always did."""
    mid = str(mid or "").strip()
    if not mid:
        return 400, {"ok": False, "error": {"message":
            "send ?id=… - a model's id from GET /models/registry"}}
    from serve import model_adopt, router_swap       # function level: the one-way import rule
    reg = registry(svc, cfg)
    row = next((m for m in reg["models"] if m.get("id") == mid), None)
    if row is None:
        return 404, {"ok": False, "error": {"message": f"no model {mid} in the registry (moved or deleted?)"}}
    return 200, model_adopt.plan(row, router_swap.config_dir(svc))


def _vision_exe_for(cfg: dict) -> Path:
    """Locate icarus-vision beside the model's engine binary, falling back to ROOT/engine/."""
    exe = str(cfg.get("exe") or "")
    if exe:
        near = Path(exe).parent / _VISION_EXE
        if near.is_file():
            return near
    return ROOT / "engine" / _VISION_EXE


def _vision_threads() -> int:
    return max(1, (os.cpu_count() or 4) // 2)


def _strip_vision_flag(raw: str) -> str:
    """Remove standalone --vision tokens from a custom_args string without touching other flags."""
    try:
        toks = shlex.split(raw)
    except ValueError:
        return raw
    kept = [t for t in toks if t != "--vision"]
    if len(kept) == len(toks):
        return raw
    return shlex.join(kept)


def model_vision(svc, cfg, body):
    """POST /models/vision {"id": …, "enabled": true|false, "mmproj": optional, "gpu": optional}:
    toggle a configured model's vision encoder on or off, auto-detecting mmproj*.gguf in its folder (or
    parent folder) when enabling and writing/removing the "vision" block in its run config atomically."""
    mid = str(body.get("id") or "").strip()
    if not mid:
        return 400, {"ok": False, "error": {"message":
            "send {\"id\": …, \"enabled\": true|false} - a model's id from GET /models/registry"}}
    enabled = body.get("enabled")
    if not isinstance(enabled, bool):
        return 400, {"ok": False, "error": {"message": "\"enabled\" must be true or false"}}
    from serve import router_swap                    # function level: net_pool <-> router_swap, one way
    reg = registry(svc, cfg)
    row = next((m for m in reg["models"] if m.get("id") == mid), None)
    if row is None:
        return 404, {"ok": False, "error": {"message": f"no model {mid} in the registry (moved or deleted?)"}}
    cfg_path = router_swap.find_config_for(row, router_swap.config_dir(svc))
    if cfg_path is None:
        return 409, {"ok": False, "error": {"message":
            f"{row.get('title') or mid} has no run config yet - set it up first"}}
    target = router_swap.read_config(cfg_path)
    if not target:
        return 500, {"ok": False, "error": {"message": f"could not read {cfg_path}"}}
    args = list(target.get("args") or [])
    mmproj_path = None
    if enabled:
        req_mm = str(body.get("mmproj") or "").strip()
        existing_vis = target.get("vision") if isinstance(target.get("vision"), dict) else {}
        existing_mm = str(existing_vis.get("mmproj") or "").strip()
        for cand in (req_mm, existing_mm, str(row.get("mmproj") or "").strip()):
            if cand and Path(cand).is_file():
                mmproj_path = str(Path(cand).resolve())
                break
        if not mmproj_path:
            mmproj_path = find_mmproj(row.get("path"), arch=row.get("family"))
        if not mmproj_path or not Path(mmproj_path).is_file():
            return 400, {"ok": False, "error": {"message":
                f"no matching mmproj*.gguf found in {Path(str(row.get('path') or '.')).parent}"}}
        model_arg = str(row.get("path") or "")
        for i, a in enumerate(args):
            if a in ("--native", "--pack") and i + 1 < len(args):
                model_arg = str(args[i + 1])
                break
        vexe = str(_vision_exe_for(target))
        cpu_enc = {"exe": vexe, "gpu": False, "max_tokens": 256, "threads": _vision_threads()}
        use_gpu = body.get("gpu")
        if not isinstance(use_gpu, bool):
            use_gpu = bool(existing_vis.get("gpu")) if existing_vis else False
        if use_gpu:
            vis_cfg = {"mmproj": mmproj_path, "model": model_arg, "exe": vexe, "gpu": True,
                       "max_tokens": 1024, "fallback": cpu_enc}
            if target.get("gpu_pci"):
                vis_cfg["gpu_pci"] = target["gpu_pci"]
        else:
            vis_cfg = {"mmproj": mmproj_path, "model": model_arg, **cpu_enc}
        target["vision"] = vis_cfg
        if "--vision" not in args:
            args.append("--vision")
        target["args"] = args
    else:
        target.pop("vision", None)
        target["args"] = [a for a in args if a != "--vision"]
        if isinstance(target.get("custom_args"), str) and "--vision" in target["custom_args"]:
            cleaned = _strip_vision_flag(target["custom_args"])
            if cleaned:
                target["custom_args"] = cleaned
            else:
                target.pop("custom_args", None)
        mmproj_path = row.get("mmproj")
    try:
        if cfg_path.exists():
            shutil.copy2(cfg_path, cfg_path.with_name(cfg_path.name + ".bak"))
        tmp = cfg_path.with_name(cfg_path.name + ".tmp")
        tmp.write_text(json.dumps(target, indent=1), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, cfg_path)
    except OSError as e:
        return 500, {"ok": False, "error": {"message": f"could not save {cfg_path.name}: {e}"}}
    _invalidate_registry_cache()
    reload_needed = bool(reg.get("active") == mid and _loaded(svc))
    return 200, {
        "ok": True,
        "id": mid,
        "vision_enabled": enabled,
        "mmproj": mmproj_path,
        "mmproj_name": Path(mmproj_path).name if mmproj_path else None,
        "reload": reload_needed,
    }
