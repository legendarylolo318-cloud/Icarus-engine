# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""net_pool's job cancellation (POST /models/install/cancel -> cancel_job). Everything runs against
fakes and tmp folders: no download ever starts (a fake huggingface_hub module blocks on an event),
setup.py is never run (a fake Popen blocks until killed), and the pool's state file is redirected
into a tmp folder - no test touches the live server (:8095) or the real ~/.config/xestrata."""
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve import net_pool


class FakeSvc:
    """The pieces of serve.Service the job paths touch: config_path (router_swap.config_dir)."""

    def __init__(self, config_path=None):
        self.config_path = config_path


class BlockingSetupProc:
    """A setup.py that never finishes on its own: its stdout blocks until kill() releases it."""

    def __init__(self):
        self.released = threading.Event()
        self.kills = 0
        self.stdout = self._lines()

    def _lines(self):
        self.released.wait(timeout=10)
        return
        yield                                     # pragma: no cover - keeps this a generator

    def kill(self):
        self.kills += 1
        self.released.set()

    def wait(self):
        self.released.wait(timeout=10)
        return -9


class FakeHub(types.ModuleType):
    """A huggingface_hub stand-in: snapshot_download blocks until the test releases it."""

    def __init__(self):
        super().__init__("huggingface_hub")
        self.repos = []
        self.started = threading.Event()
        self.release = threading.Event()

    def snapshot_download(self, repo, **kwargs):
        self.repos.append(repo)
        self.started.set()
        self.release.wait(timeout=10)
        return "/fake/local_dir"


class CancelTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_dir = self.root / "config"
        self.cfg_dir.mkdir()
        self.svc = FakeSvc(config_path=str(self.cfg_dir / "run.json"))
        self.state = self.root / "net_pool.json"
        net_pool._JOBS.clear()
        net_pool._CANCELLED.clear()
        net_pool._STOPPERS.clear()
        self._patches = [mock.patch.object(net_pool, "state_path", return_value=self.state)]
        for p in self._patches:
            p.start()

    def tearDown(self):
        net_pool._JOBS.clear()
        net_pool._CANCELLED.clear()
        net_pool._STOPPERS.clear()
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    # -- helpers ------------------------------------------------------------------

    def make_job(self, source="install x", state="downloading"):
        """A job record the way install()/model_setup() create one (no worker started)."""
        with net_pool._state_lock:
            st = net_pool.load_state()
            jid = net_pool._new_job(st, source, state)
            net_pool.save_state(st)
        return jid

    def rec(self, jid):
        return json.loads(self.state.read_text(encoding="utf-8"))["jobs"][jid]

    def row(self):
        gguf = self.root / "models" / "M-00001-of-00003.gguf"
        gguf.parent.mkdir(exist_ok=True)
        gguf.write_bytes(b"")               # the setup path only checks that the path exists
        return {"id": "m1", "title": "Model One", "family": "", "path": str(gguf),
                "_files": [str(gguf)], "_match": "m1", "status": "unloaded", "configured": False}

    # -- the endpoint's guards ------------------------------------------------------

    def test_missing_job_id_is_a_400(self):
        for arg in (None, "", "   "):
            code, obj = net_pool.cancel_job(arg)
            self.assertEqual(code, 400, arg)
            self.assertIn("job", obj["error"]["message"])

    def test_a_parsed_body_is_accepted_too(self):
        # the server dispatch may hand the whole {"job": …} object over instead of its value
        jid = self.make_job()
        code, obj = net_pool.cancel_job({"job": jid})
        self.assertEqual((code, obj["ok"], obj["job"]), (200, True, jid))

    def test_unknown_job_is_a_404(self):
        code, obj = net_pool.cancel_job("nosuchjob")
        self.assertEqual(code, 404)
        self.assertIn("nosuchjob", obj["error"]["message"])

    def test_finished_job_is_a_409(self):
        for st in ("done", "error"):
            jid = self.make_job(state=st)
            code, obj = net_pool.cancel_job(jid)
            self.assertEqual(code, 409, st)
            self.assertIn("already finished", obj["error"]["message"])
            self.assertEqual(net_pool.job_view(jid)["state"], st)   # untouched

    def test_cancel_twice_is_a_409(self):
        jid = self.make_job()
        self.assertEqual(net_pool.cancel_job(jid)[0], 200)
        code, obj = net_pool.cancel_job(jid)
        self.assertEqual(code, 409)
        self.assertIn("already cancelled", obj["error"]["message"])

    def test_a_job_only_in_the_state_file_can_be_cancelled(self):
        # as after a server restart: the live mirror is gone, the record survived in the file
        jid = self.make_job(state="downloading")
        net_pool._JOBS.pop(jid, None)
        code, obj = net_pool.cancel_job(jid)
        self.assertEqual(code, 200)
        self.assertEqual(obj["state"], "cancelled")
        self.assertEqual(net_pool.job_view(jid)["state"], "cancelled")

    # -- the cancel itself -----------------------------------------------------------

    def test_cancel_marks_the_record_and_persists_it(self):
        jid = self.make_job(source="install org/repo")
        code, obj = net_pool.cancel_job(jid)
        self.assertEqual((code, obj["ok"], obj["job"], obj["state"]), (200, True, jid, "cancelled"))
        j = net_pool.job_view(jid)
        self.assertEqual(j["state"], "cancelled")
        self.assertTrue(j["message"])                                 # a clear message, not a blank card
        self.assertEqual(self.rec(jid)["state"], "cancelled")         # the state file kept it

    def test_a_cancelled_job_ignores_worker_writes(self):
        # the guard: a worker that finishes (or fails) late must not resurrect the job
        jid = self.make_job()
        net_pool.cancel_job(jid)
        net_pool._set_job(jid, state="done", progress=100.0)
        self.assertEqual(net_pool.job_view(jid)["state"], "cancelled")
        self.assertEqual(net_pool.job_view(jid)["progress"], 0.0)
        net_pool._set_job(jid, state="error", error="too late")
        self.assertEqual(net_pool.job_view(jid)["state"], "cancelled")
        net_pool._set_job(jid, force=True, state="done")              # only the cancel path forces
        self.assertEqual(net_pool.job_view(jid)["state"], "done")

    # -- setup jobs --------------------------------------------------------------------

    def test_cancel_before_the_setup_worker_starts_skips_setup_py(self):
        # the race window: the job exists, but the worker thread has not popped setup.py yet
        jid = self.make_job(source="Model One", state="setting")
        self.assertEqual(net_pool.cancel_job(jid)[0], 200)
        calls = []
        hooks = {"python": "PY", "cwd": str(self.root),
                 "popen": lambda argv, cwd: calls.append(list(argv))}
        net_pool._run_setup(jid, ["PY", "setup.py"], hooks)
        self.assertEqual(calls, [])                                    # setup.py never ran
        self.assertEqual(net_pool.job_view(jid)["state"], "cancelled")
        self.assertNotIn(jid, net_pool._STOPPERS)

    def test_cancel_kills_a_running_setup_and_stays_cancelled(self):
        proc = BlockingSetupProc()
        threads = []

        def spawn(fn):
            t = threading.Thread(target=fn, daemon=True)
            threads.append(t)
            t.start()

        hooks = {"python": "PY", "cwd": str(self.root), "spawn": spawn,
                 "popen": lambda argv, cwd: proc}
        reg = {"models": [self.row()], "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg):
            code, resp = net_pool.model_setup(self.svc, {}, {"id": "m1"}, hooks=hooks)
        self.assertEqual(code, 200)
        jid = resp["job"]
        deadline = time.time() + 5
        while jid not in net_pool._STOPPERS and time.time() < deadline:
            time.sleep(0.01)
        self.assertIn(jid, net_pool._STOPPERS)                         # the worker is running setup.py
        code, obj = net_pool.cancel_job(jid)
        self.assertEqual((code, obj["ok"], obj["state"]), (200, True, "cancelled"))
        self.assertEqual(proc.kills, 1)                                # the stopper killed it
        for t in threads:
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
        j = net_pool.job_view(jid)
        self.assertEqual(j["state"], "cancelled")                      # the worker's late write was ignored
        self.assertEqual(self.rec(jid)["state"], "cancelled")
        self.assertNotIn(jid, net_pool._STOPPERS)                      # deregistered on the way out

    # -- Hugging Face download jobs ------------------------------------------------------

    def test_cancel_before_the_download_thread_starts(self):
        hub = FakeHub()
        jid = self.make_job(source="install org/repo")
        self.assertEqual(net_pool.cancel_job(jid)[0], 200)
        with mock.patch.object(net_pool, "_settings", return_value={"data_dir": str(self.root / "data")}), \
                mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            net_pool._hf_download(jid, "org/repo")     # called exactly as the worker thread would
        self.assertEqual(hub.repos, [])                                 # the transfer never started
        self.assertEqual(net_pool.job_view(jid)["state"], "cancelled")

    def test_cancel_a_running_download_and_the_thread_cannot_resurrect_it(self):
        hub = FakeHub()
        jid = self.make_job(source="install org/repo")
        t = threading.Thread(target=net_pool._hf_download, args=(jid, "org/repo"), daemon=True)
        with mock.patch.object(net_pool, "_settings", return_value={"data_dir": str(self.root / "data")}), \
                mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            t.start()
            self.assertTrue(hub.started.wait(timeout=5))                # the transfer is running
            code, obj = net_pool.cancel_job(jid)
            self.assertEqual((code, obj["ok"], obj["state"]), (200, True, "cancelled"))
            hub.release.set()                                           # the transfer "finishes" late
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
        j = net_pool.job_view(jid)
        self.assertEqual(j["state"], "cancelled")                       # the late done write was ignored
        self.assertEqual(self.rec(jid)["state"], "cancelled")
        st = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertEqual(st["dirs"], [])                                # a cancelled download registers no folder

    def test_install_returns_a_cancellable_job(self):
        # the real dispatch path: install() spawns the download thread, the job cancels mid-flight
        hub = FakeHub()
        with mock.patch.object(net_pool, "_settings", return_value={"data_dir": str(self.root / "data")}), \
                mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            code, resp = net_pool.install(self.svc, {}, {"hf": "org/repo"})
            self.assertEqual(code, 200)
            jid = resp["job"]
            self.assertTrue(hub.started.wait(timeout=5))                # the fake transfer is running
            self.assertEqual(net_pool.cancel_job(jid)[0], 200)
            hub.release.set()
            time.sleep(0.3)                                             # let the worker reach its check
        self.assertEqual(net_pool.job_view(jid)["state"], "cancelled")


if __name__ == "__main__":
    unittest.main(verbosity=2)