# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/test_wizard_build.py - serve/wizard_build.py against a FAKE build command, end to end through real
Popen threads.  Every build is a small python script generated in a tmp dir (it prints lines, sleeps, exits
with a chosen code); the job records, the log dir and the environment are redirected into tmp, so no test runs
the real toolchain, touches the live server (:8095) or writes ~/.config/xestrata or ~/.local/state."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import wizard_build


def script_text(body: str) -> str:
    """A fake build script: its body runs under `sys.executable -u`, so prints stream unbuffered."""
    return "import sys, time\n" + body


class WizardBuildTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.logs = self.root / "logs"
        wizard_build._JOBS.clear()
        # XDG_STATE_HOME into the tmp dir: even a stray default log_dir() lands here, never in ~/.local/state
        self._env = mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "xdg-state")}, clear=False)
        self._env.start()
        os.environ.pop(wizard_build.ENV_CMD, None)

    def tearDown(self):
        # a test that ends with a build still running must not leak its process or its open log file
        for j in list(wizard_build._JOBS.values()):
            f = j.get("_file")
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass
            p = j.get("proc")
            if p is not None:
                try:
                    p.kill()
                except OSError:
                    pass
                try:
                    if p.stdout is not None:
                        p.stdout.close()
                except (OSError, AttributeError):
                    pass
        wizard_build._JOBS.clear()
        self._env.stop()
        self._tmp.cleanup()

    # -- helpers ------------------------------------------------------------------

    def script(self, name: str, body: str) -> Path:
        p = self.root / name
        p.write_text(script_text(body), encoding="utf-8")
        return p

    def py(self, *args) -> list:
        return [sys.executable, "-u", *args]

    def hooks(self, command, **over) -> dict:
        """The job's world: the fake command, a tmp cwd and a tmp log dir; spawn/timer/popen stay real."""
        h = {"command": command, "cwd": str(self.root), "log_dir": lambda: self.logs}
        h.update(over)
        return h

    def start(self, body=None, command=None, **over):
        return wizard_build.start_build(body if body is not None else {"model": "test-model"},
                                        self.hooks(command, **over))

    def wait_for(self, jid: str, timeout: float = 20.0):
        """Poll the job until it leaves "building" (the wizard polls too); fail the test when it never does."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            j = wizard_build.job_view(jid)
            if j is not None and j["state"] != "building":
                return j
            time.sleep(0.05)
        self.fail(f"build {jid} was still running after {timeout}s")

    def log_file(self, j) -> Path:
        p = Path(j["log"])
        self.assertTrue(p.is_file(), f"the log file {p} was not written")
        return p

    # -- the contract's happy path -------------------------------------------------

    def test_start_polls_to_done_with_log_file(self):
        s = self.script("ok.py", 'print("fake build starting")\nprint("compiling")\n'
                                 'print("PROGRESS: 40")\ntime.sleep(0.4)\nprint("built")\n')
        code, resp = self.start(command=self.py(str(s)))
        self.assertEqual(code, 200)
        self.assertTrue(resp["ok"])
        jid = resp["job"]
        self.assertEqual(resp["state"], "building")
        self.assertEqual(wizard_build.job_view(jid)["state"], "building")   # the start->building transition
        j = self.wait_for(jid)
        self.assertEqual(j["state"], "done")
        self.assertEqual(j["progress"], 100.0)
        self.assertEqual(j["error"], "")
        text = self.log_file(j).read_text(encoding="utf-8")
        for line in ("fake build starting", "compiling", "built"):
            self.assertIn(line, text)
        # the wizard's tail route answers the finished job's state and its remaining lines
        code, resp = wizard_build.build_log(1000)
        self.assertEqual(code, 200)
        self.assertEqual(resp["state"], "done")
        self.assertEqual(resp["job"], jid)
        self.assertIn("built", resp["lines"])

    def test_progress_line_feeds_the_bar(self):
        s = self.script("prog.py", 'print("PROGRESS: 40")\ntime.sleep(0.8)\nprint("done doing")\n')
        code, resp = self.start(command=self.py(str(s)))
        self.assertEqual(code, 200)
        deadline = time.time() + 5.0
        seen = None
        while time.time() < deadline:
            j = wizard_build.job_view(resp["job"])
            if j["progress"] == 40.0:
                seen = j
                break
            time.sleep(0.05)
        self.assertIsNotNone(seen, "the PROGRESS line never reached the job's progress")
        assert seen is not None
        self.assertEqual(seen["state"], "building")
        self.assertEqual(self.wait_for(resp["job"])["state"], "done")

    def test_model_placeholder_reaches_the_command(self):
        s = self.script("model.py", 'print("model=" + (sys.argv[1] if len(sys.argv) > 1 else ""))\n')
        code, resp = self.start(body={"model": "ornith-1.5"}, command=self.py(str(s), "{model}"))
        self.assertEqual(code, 200)
        j = self.wait_for(resp["job"])
        self.assertEqual(j["state"], "done")
        self.assertIn("model=ornith-1.5", self.log_file(j).read_text(encoding="utf-8"))

    # -- the log tail ----------------------------------------------------------------

    def test_log_tail_truncates_and_advances(self):
        n = 300
        expected = [f"line {i:03d}" for i in range(n)]
        s = self.script("many.py", "\n".join(f'print("line {i:03d}")' for i in range(n)) + "\n")
        code, resp = self.start(command=self.py(str(s)))
        self.assertEqual(code, 200)
        j = self.wait_for(resp["job"])
        self.assertEqual(j["state"], "done")
        self.assertEqual(len(self.log_file(j).read_text(encoding="utf-8").splitlines()), n)  # the file keeps all
        code, resp = wizard_build.build_log(50)                        # one tail may carry at most 50
        self.assertEqual(code, 200)
        self.assertEqual(resp["lines"], expected[-50:])                # the OLDEST of the burst are dropped
        code, resp = wizard_build.build_log(50)
        self.assertEqual(resp["lines"], [])                            # the cursor moved past them: no repeats
        code, resp = wizard_build.build_log()                          # the wizard's default tail
        self.assertEqual(code, 200)
        self.assertLessEqual(len(resp["lines"]), 120)

    def test_log_tail_while_running_streams(self):
        s = self.script("stream.py", 'print("first")\ntime.sleep(0.4)\nprint("second")\ntime.sleep(0.4)\n')
        code, resp = self.start(command=self.py(str(s)))
        self.assertEqual(code, 200)
        seen = []
        deadline = time.time() + 5.0
        while time.time() < deadline:
            _, r = wizard_build.build_log(120)
            seen.extend(r["lines"])
            if "second" in seen:
                break
            time.sleep(0.05)
        self.assertIn("first", seen)
        self.assertIn("second", seen)
        self.assertEqual(len(seen), len(set(seen)))                    # a delta: no line arrives twice
        self.assertEqual(self.wait_for(resp["job"])["state"], "done")

    def test_no_job_yet_is_404(self):
        code, resp = wizard_build.build_log(120)
        self.assertEqual(code, 404)
        self.assertIsInstance(resp["error"], str)
        self.assertIsNone(wizard_build.job_view("nope"))
        self.assertIsNone(wizard_build.active())

    # -- the failure paths ----------------------------------------------------------

    def test_nonzero_exit_is_failed_with_the_tail(self):
        s = self.script("bad.py", 'print("fake build: something broke")\nsys.exit(3)\n')
        code, resp = self.start(command=self.py(str(s)))
        self.assertEqual(code, 200)
        j = self.wait_for(resp["job"])
        self.assertEqual(j["state"], "failed")                         # the wizard's "failed" family
        self.assertIn("something broke", j["error"])                   # the last line is the reason
        self.assertIn("something broke", self.log_file(j).read_text(encoding="utf-8"))
        code, resp = wizard_build.build_log(120)
        self.assertEqual(resp["state"], "failed")
        self.assertIn("something broke", resp["error"])

    def test_timeout_kills_the_build(self):
        s = self.script("hang.py", 'print("starting")\ntime.sleep(30)\n')
        code, resp = self.start(command=self.py(str(s)), timeout=0.6)
        self.assertEqual(code, 200)
        j = self.wait_for(resp["job"])
        self.assertEqual(j["state"], "failed")
        self.assertIn("was stopped", j["error"])

    def test_cancel_ends_failed_cancelled(self):
        s = self.script("long.py", 'print("going")\ntime.sleep(30)\n')
        code, resp = self.start(command=self.py(str(s)))
        self.assertEqual(code, 200)
        deadline = time.time() + 5.0
        while time.time() < deadline:                                   # wait until the process is up and logging
            if "going" in (wizard_build.job_view(resp["job"])["lines"] or []):
                break
            time.sleep(0.05)
        code, cresp = wizard_build.cancel_build()
        self.assertEqual(code, 200)
        self.assertEqual(cresp["job"], resp["job"])
        j = self.wait_for(resp["job"])
        self.assertEqual(j["state"], "failed")
        self.assertIn("cancelled", j["error"])
        code, cresp = wizard_build.cancel_build()
        self.assertEqual(code, 404)                                     # nothing runs anymore

    # -- concurrency and the command seam ---------------------------------------------

    def test_busy_is_409_then_a_new_build_runs(self):
        s = self.script("slow.py", 'print("slow build")\ntime.sleep(1.5)\nprint("done slow")\n')
        code, a = self.start(command=self.py(str(s)))
        self.assertEqual(code, 200)
        self.assertEqual(wizard_build.active(), a["job"])
        # the command resolves before the busy check (a server with no command answers 501, not 409),
        # so the second start carries one too - it must meet the running build, not the command seam
        code, b = self.start({"model": "other"}, command=self.py(str(s)))
        self.assertEqual(code, 409)                                     # one build at a time, like model_setup
        self.assertIsInstance(b["error"], str)                          # the wizard renders it as a string
        self.assertIn("already running", b["error"])
        self.assertEqual(wizard_build.job_view(a["job"])["state"], "building")   # the first build was untouched
        self.assertEqual(self.wait_for(a["job"])["state"], "done")
        self.assertIsNone(wizard_build.active())
        code, c = self.start(command=self.py(str(s)))                   # and a new one starts once free
        self.assertEqual(code, 200)
        self.assertNotEqual(c["job"], a["job"])
        self.assertEqual(self.wait_for(c["job"])["state"], "done")

    def test_sudo_state_never_prompts(self):
        seen = []

        def run(argv, **kw):
            seen.append(argv)
            return mock.Mock(returncode=1)
        with mock.patch.object(wizard_build.os, "geteuid", return_value=1000), \
                mock.patch.object(wizard_build.shutil, "which", return_value="/usr/bin/sudo"), \
                mock.patch.object(wizard_build.subprocess, "run", side_effect=run):
            self.assertEqual(wizard_build.sudo_state(), "password")
        self.assertEqual(seen, [["/usr/bin/sudo", "-n", "true"]])
        with mock.patch.object(wizard_build.os, "geteuid", return_value=1000), \
                mock.patch.object(wizard_build.shutil, "which", return_value="/usr/bin/sudo"), \
                mock.patch.object(wizard_build.subprocess, "run", return_value=mock.Mock(returncode=0)):
            self.assertEqual(wizard_build.sudo_state(), "ok")
        with mock.patch.object(wizard_build.os, "geteuid", return_value=1000), \
                mock.patch.object(wizard_build.shutil, "which", return_value=None):
            self.assertEqual(wizard_build.sudo_state(), "none")
        with mock.patch.object(wizard_build.os, "geteuid", return_value=0):
            self.assertEqual(wizard_build.sudo_state(), "root")

    def test_no_command_configured_is_501(self):
        code, resp = wizard_build.start_build({"model": "x"},
                                              {"cwd": str(self.root), "log_dir": lambda: self.logs})
        self.assertEqual(code, 501)                                     # the wizard's "missing": it falls back
        self.assertIn(wizard_build.ENV_CMD, resp["error"])
        self.assertEqual(wizard_build._JOBS, {})
        self.assertFalse(self.logs.exists())                            # nothing was created for a 501

    def test_env_override_runs(self):
        s = self.script("env.py", 'print("from env")\n')
        os.environ[wizard_build.ENV_CMD] = f'"{sys.executable}" -u "{s}"'
        code, resp = wizard_build.start_build({"model": ""},
                                              {"cwd": str(self.root), "log_dir": lambda: self.logs})
        self.assertEqual(code, 200)
        j = self.wait_for(resp["job"])
        self.assertEqual(j["state"], "done")
        self.assertIn("from env", self.log_file(j).read_text(encoding="utf-8"))

    def test_broken_env_override_degrades_to_501(self):
        os.environ[wizard_build.ENV_CMD] = '"unclosed quote'
        code, resp = wizard_build.start_build({}, {"cwd": str(self.root), "log_dir": lambda: self.logs})
        self.assertEqual(code, 501)

    def test_command_as_string_is_shlex_split(self):
        s = self.script("strcmd.py", 'print("string command")\n')
        code, resp = self.start(command=f'"{sys.executable}" -u "{s}"')
        self.assertEqual(code, 200)
        j = self.wait_for(resp["job"])
        self.assertEqual(j["state"], "done")
        self.assertIn("string command", self.log_file(j).read_text(encoding="utf-8"))

    # -- record keeping ----------------------------------------------------------------

    def test_old_jobs_are_trimmed(self):
        s = self.script("quick.py", 'print("quick")\n')
        for _ in range(wizard_build._MAX_JOBS + 3):
            code, resp = self.start(command=self.py(str(s)))
            self.assertEqual(code, 200)
            self.wait_for(resp["job"])
        self.assertLessEqual(len(wizard_build._JOBS), wizard_build._MAX_JOBS)
        newest = max(wizard_build._JOBS, key=lambda k: wizard_build._JOBS[k]["at"])
        self.assertEqual(wizard_build.job_view(newest)["state"], "done")

    def test_job_view_carries_a_snapshot_of_the_lines(self):
        s = self.script("snap.py", 'print("one")\nprint("two")\n')
        code, resp = self.start(command=self.py(str(s)))
        self.wait_for(resp["job"])
        view = wizard_build.job_view(resp["job"])
        self.assertEqual(view["lines"][-2:], ["one", "two"])
        self.assertEqual(view["state"], "done")
        self.assertNotIn("_file", view)                                 # the record's internals stay out


if __name__ == "__main__":
    unittest.main(verbosity=2)