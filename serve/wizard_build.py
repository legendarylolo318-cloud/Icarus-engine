# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/wizard_build.py - the first-run wizard's Build step as a job (the build section of serve/web/wizard.js).

The client contract (wizard.js, fixed): POST /wizard/build {"model": <health's model>} answers {"job": <id>};
while the step is open the page polls GET /wizard/build/log?tail=120 every 1.6 s and renders what comes back -
`lines` (or `text`) appended to the live log, `progress` (0-100) into the bar, `state`/`status` deciding when it
stops ("done"-family: done/complete/completed/ready/ok; "error"-family: error/failed/fail; anything else keeps it
polling) and `log`/`log_path`/`error` for the failure panel's "Full log: <path>" line.  GET /wizard/build/<job>
answers the same fields for one job (the wizard's fallback when the log tail is unreachable; its `lines` are a
snapshot of the last ones, not a delta - the log tail route is the streaming one).  This module is that backend:
one build job at a time, its command run with Popen (stdout+stderr merged), every line kept in a bounded ring
buffer per job and mirrored to a log file, the job cancelable.

What the build command actually is depends on the host - a compile pipeline, a model download, setup.py - so it
is resolved here, never assumed (the seam): hooks["command"] first (tests), then the ICARUS_WIZARD_BUILD
environment variable (shlex-split; a "{model}" inside an argument is replaced with the body's model), and with
neither, start_build answers 501 - which the wizard reads as "no such route" (404/405/501 are its "missing"
codes) and degrades to its POST /models/install fallback (contract §6) or the "run ./setup.sh" notice.  A build
can take hours (an engine compile plus a 60-110 GB model download), so the guard is BUILD_TIMEOUT_S, not the
half hour net_pool's single-model setup uses; a killed or failed build reports why in `error` and ends "failed",
a build that ran to exit 0 ends "done" - exactly the two terminal states the wizard renders.

Concurrency: one build at a time (two builds would fight over the same build folder and disk).  While one runs,
start_build answers 409 like net_pool.model_setup's busy check; the wizard disables its Start button while a
build runs, so a 409 only reaches the page from a second client, where it renders as the failure panel's message
with a Retry.  Jobs live in this process only - a server restart forgets them (the wizard re-runs anyway) while
the log files stay where they are.  The last _MAX_JOBS job records are kept; their log files are not touched.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from serve import places

ROOT = Path(__file__).resolve().parents[1]   # the repo root, like net_pool's: the build usually runs from here

ENV_CMD = "ICARUS_WIZARD_BUILD"   # the host's seam: the build command to run (shlex-split), e.g. its compile script
BUILD_TIMEOUT_S = 4 * 3600.0     # a build past this is killed (a compile plus a big download can take hours)
LOG_LINES_MAX = 4000             # the ring buffer's lines per job (memory stays bounded however verbose the build)
LOG_FILE_MAX = 64 << 20          # past this many bytes the log file stops growing (the ring buffer keeps the tail)
LINE_MAX = 400                   # characters kept per log line, like net_pool's setup log
JOB_LINES_VIEW = 120             # the lines a job view carries (the wizard's fallback tail)
DEFAULT_TAIL = 120               # what the wizard asks for (wizard/build/log?tail=120)
TAIL_MAX = 2000                  # more than this in one tail call is cut down to this
_MAX_JOBS = 10                   # job records kept; the log files of older ones stay on disk

# a build tool opts into the wizard's progress bar by printing a line like this (0-100)
_PROGRESS = re.compile(r"(?i)^\s*progress[:\s]+(\d{1,3})\s*%?\s*$")

_lock = threading.Lock()
_JOBS: dict = {}                                    # jid -> this process's live build-job records


# --------------------------------------------------------------------------- the command (the seam)

def command_for(body, hooks) -> list | None:
    """The build command to run, resolved and ready to spawn, or None when none is configured.

    hooks["command"] wins (a list, or a string shlex splits - tools/test_wizard_build.py drives fakes through
    it); else the ICARUS_WIZARD_BUILD environment variable (an unbalanced quote in it reads as "none", so a bad
    override degrades the wizard instead of failing it).  A "{model}" inside any argument becomes the body's
    model, so the host's command can take the wizard's model without this module knowing its shape."""
    cmd = (hooks or {}).get("command")
    if cmd:
        try:
            argv = [str(x) for x in (cmd if isinstance(cmd, (list, tuple)) else shlex.split(str(cmd)))]
        except ValueError:
            return None
    else:
        env = os.environ.get(ENV_CMD, "").strip()
        if not env:
            return None
        try:
            argv = shlex.split(env)
        except ValueError:
            return None
    argv = [a for a in argv if a != ""]
    if not argv:
        return None
    model = str((body or {}).get("model") or "").strip()
    return [a.replace("{model}", model) for a in argv]


def _hooks() -> dict:
    """The real world for one build job.  Tests replace any entry (see tools/test_wizard_build.py)."""
    return {
        "cwd": str(ROOT),
        "spawn": lambda fn: threading.Thread(target=fn, daemon=True).start(),
        "popen": lambda argv, cwd: subprocess.Popen(
            argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1),
        "timer": lambda secs, fn: threading.Timer(secs, fn),
        "timeout": BUILD_TIMEOUT_S,
        "log_dir": lambda: places.user_dir("state") / "wizard-build",
    }


# --------------------------------------------------------------------------- the job records

def _set(jid: str, **fields) -> None:
    """Update a job record (under the lock); a record trimmed away in the meantime is simply gone."""
    with _lock:
        job = _JOBS.get(jid)
        if job is not None:
            job.update(fields)


def _append(jid: str, text: str) -> None:
    """One build line into the job's ring buffer and its log file; never raises (a broken log must not
    take the reader - and with it the job's end state - down)."""
    with _lock:
        job = _JOBS.get(jid)
        if job is None:
            return
        line = text[:LINE_MAX]
        job["lines"].append(line)
        if len(job["lines"]) > LOG_LINES_MAX:
            dropped = len(job["lines"]) - LOG_LINES_MAX
            del job["lines"][:dropped]
            job["cursor"] = max(0, job.get("cursor", 0) - dropped)
        f = job.get("_file")
        if f is not None and not job.get("_file_full"):
            try:
                f.write(line + "\n")
                f.flush()
                job["_bytes"] = job.get("_bytes", 0) + len(line) + 1
                if job["_bytes"] > LOG_FILE_MAX:
                    job["_file_full"] = True
                    f.close()
                    job["_file"] = None
            except (OSError, ValueError):
                job["_file"] = None
                job["log_broken"] = True


def _trim() -> None:
    """Drop the oldest finished jobs past _MAX_JOBS (under the lock; a running job is never dropped)."""
    while len(_JOBS) > _MAX_JOBS:
        done = sorted((k for k, j in _JOBS.items() if j["state"] != "building"),
                      key=lambda k: _JOBS[k].get("at", 0))
        if not done:
            return
        _JOBS.pop(done[0], None)


def _drain(job: dict, tail: int) -> list:
    """The job's lines since the last drain, at most `tail` of them (under the lock): when more arrived than
    one tail may carry, the oldest of the batch are dropped and the cursor moves past them - the wizard's
    1.6 s poll appends what it gets, so a delta (capped) is what keeps its log from repeating itself."""
    lines = job["lines"]
    cur = min(job.get("cursor", 0), len(lines))
    batch = lines[cur:]
    if len(batch) > tail:
        batch = batch[-tail:]           # more arrived than one tail may carry: keep the newest
    job["cursor"] = len(lines)          # a delta: everything up to now is consumed (the wizard appends)
    return [str(x) for x in batch]


# --------------------------------------------------------------------------- POST /wizard/build

def sudo_state() -> str:
    """The wizard's permission check: "root" (running as root), "ok" (sudo works without a password now),
    "password" (sudo is there and will ask for one on this PC's terminal), "none" (no sudo; on Windows
    too).  `sudo -n` never prompts, so the check cannot hang the server."""
    if os.name != "posix":
        return "none"
    if os.geteuid() == 0:
        return "root"
    exe = shutil.which("sudo")
    if not exe:
        return "none"
    try:
        r = subprocess.run([exe, "-n", "true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return "password"
    return "ok" if r.returncode == 0 else "password"


def start_build(body, hooks=None) -> tuple:
    """POST /wizard/build {"model": …}: start the configured build command as a job.  Returns (status, body):
    200 {"ok": True, "job": <id>, …} the wizard polls, 409 while another build runs, 501 when no command is
    configured (the wizard's "missing" code - it falls back to /models/install).  `hooks` replaces pieces of
    the real world (tools/test_wizard_build.py drives a fake build script through it)."""
    body = body if isinstance(body, dict) else {}
    hooks = {**_hooks(), **(hooks or {})}
    argv = command_for(body, hooks)
    if argv is None:
        why = (f"no build command is configured for this server (set {ENV_CMD} to one) - "
               "installing the model from the wizard's folder instead")
        return 501, {"ok": False, "error": why, "message": why}
    with _lock:
        busy = next((j for j in _JOBS.values() if j["state"] == "building"), None)
        if busy is not None:
            why = (f"a build is already running ({busy.get('source') or 'the last build'}) - "
                   "wait for it to finish")
            return 409, {"ok": False, "error": why, "message": why}
        jid = uuid.uuid4().hex[:12]
        log_path = ""
        try:
            d = Path(str(hooks["log_dir"]()))
            d.mkdir(parents=True, exist_ok=True)
            log_path = str(d / f"wizard-build-{time.strftime('%Y%m%d-%H%M%S')}-{jid}.log")
        except (OSError, TypeError, ValueError):
            log_path = ""                     # the log file is a convenience: the ring buffer still tails
        rec = {"id": jid, "source": " ".join(argv)[:200], "model": str(body.get("model") or "").strip(),
               "state": "building", "progress": None, "error": "", "at": time.time(), "finished": None,
               "log": log_path, "lines": [], "cursor": 0, "cancelled": False, "proc": None,
               "_file": None, "_bytes": 0, "_hooks": hooks}
        _JOBS[jid] = rec
        _trim()
    hooks["spawn"](lambda: _run_job(jid, argv, hooks))
    return 200, {"ok": True, "job": jid, "state": "building", "log": log_path}


def _run_job(jid: str, argv: list, hooks: dict) -> None:
    """Run one build command to the end: every stdout+stderr line into the job's ring buffer and log file,
    a "PROGRESS: <n>" line into the job's progress, exit 0 -> done, anything else (including a kill after
    the timeout, or a cancel) -> failed with the last line as the reason.  Never raises: the job reports
    its own failure, like net_pool._run_setup."""
    try:
        proc = hooks["popen"](argv, hooks["cwd"])
    except OSError as e:
        _set(jid, state="failed", error=f"cannot start the build: {e}"[:300], finished=time.time())
        return
    with _lock:
        job = _JOBS.get(jid)
        if job is not None:
            job["proc"] = proc
            if job.get("log"):
                try:
                    job["_file"] = open(job["log"], "a", encoding="utf-8", errors="replace")
                except OSError:
                    job["log_broken"] = True

    killed = {"flag": False}

    def _kill():
        killed["flag"] = True
        try:
            proc.kill()
        except OSError:
            pass

    timeout_s = hooks.get("timeout", BUILD_TIMEOUT_S)
    timer = hooks["timer"](timeout_s, _kill)
    timer.daemon = True
    timer.start()

    last, fail_text, code = "", "", None
    try:
        for raw in proc.stdout:
            line = str(raw).rstrip("\r\n")
            _append(jid, line)
            m = _PROGRESS.match(line)
            if m:
                _set(jid, progress=float(m.group(1)))
            s = line.strip()
            if s:
                last = s
        code = proc.wait()
    except Exception as e:                                              # noqa: BLE001 - the job reports it
        fail_text = str(e)[:300]
    finally:
        timer.cancel()
        try:
            if proc.stdout is not None:
                proc.stdout.close()          # release the pipe's read end; else it leaks an fd until GC
        except (OSError, AttributeError):
            pass
        with _lock:
            job = _JOBS.get(jid)
            if job is not None and job.get("_file") is not None:
                try:
                    job["_file"].close()
                except OSError:
                    pass
                job["_file"] = None
            cancelled = bool(job and job.get("cancelled"))

    if code == 0:
        _set(jid, state="done", progress=100.0, error="", finished=time.time())
    else:
        if cancelled:
            why = "the build was cancelled"
        elif killed["flag"]:
            why = f"the build did not finish within {int(timeout_s) // 60} minutes and was stopped"
        else:
            why = fail_text or (last or f"the build exited with {code}")
        _set(jid, state="failed", error=why[:300], finished=time.time())


# --------------------------------------------------------------------------- GET /wizard/build/log, /<job>

def build_log(tail: int = DEFAULT_TAIL) -> tuple:
    """GET /wizard/build/log?tail=N: the newest job's state plus the log lines it has not sent yet (at most
    `tail`; the oldest of a longer burst are dropped - see _drain).  404 while no build ever ran, which the
    wizard counts as a miss and, thrice over, answers with its "no build service here" notice.  Unlike the
    job view this is a delta: the wizard appends what it gets to the live log every 1.6 s."""
    try:
        tail = int(tail)
    except (TypeError, ValueError):
        tail = DEFAULT_TAIL
    tail = max(1, min(tail, TAIL_MAX))
    with _lock:
        if not _JOBS:
            return 404, {"ok": False, "error": "no build job yet", "message": "no build job yet"}
        jid = max(_JOBS, key=lambda k: _JOBS[k].get("at", 0))
        job = _JOBS[jid]
        return 200, {"ok": True, "job": jid, "state": job["state"], "lines": _drain(job, tail),
                     "progress": job["progress"], "error": job["error"], "log": job["log"],
                     "source": job["source"]}


def job_view(jid: str):
    """GET /wizard/build/<id>: one job's {"state", "progress", "error", "log", "lines", …} or None - the
    wizard's fallback when the log tail route is unreachable.  `lines` here is a snapshot of the job's last
    JOB_LINES_VIEW lines (the streaming one is build_log); `message` mirrors `error`, as net_pool's does."""
    with _lock:
        j = _JOBS.get(jid)
        if j is None:
            return None
        return {"id": j["id"], "state": j["state"], "progress": j["progress"], "error": j["error"],
                "message": j["error"], "source": j["source"], "log": j["log"], "model": j["model"],
                "at": j["at"], "finished": j["finished"],
                "lines": [str(x) for x in j["lines"][-JOB_LINES_VIEW:]]}


def active() -> str | None:
    """The id of the running build, or None - what a health view would show while one runs."""
    with _lock:
        j = next((j for j in _JOBS.values() if j["state"] == "building"), None)
        return j["id"] if j is not None else None


# --------------------------------------------------------------------------- cancel (optional seam)

def cancel_build() -> tuple:
    """Stop the running build (the wizard has no cancel button today; this is the seam one can be wired to,
    and what a host's "stop" would call): the process is terminated, and killed 10 s later if it ignores the
    signal, so the busy guard can never stay pinned.  The job then ends "failed" with "the build was
    cancelled".  404 when no build runs."""
    with _lock:
        job = next((j for j in _JOBS.values() if j["state"] == "building"), None)
        if job is None:
            return 404, {"ok": False, "error": "no build is running", "message": "no build is running"}
        job["cancelled"] = True
        proc, hooks = job.get("proc"), job.get("_hooks") or _hooks()
        jid = job["id"]

    def _kill():
        try:
            proc.kill()
        except (OSError, AttributeError):
            pass

    if proc is not None:
        try:
            proc.terminate()
        except OSError:
            pass
        timer = hooks["timer"](10.0, _kill)
        timer.daemon = True
        timer.start()
    return 200, {"ok": True, "job": jid}