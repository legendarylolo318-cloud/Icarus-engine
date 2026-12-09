# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dispatch wiring for the integration wave - the server.py routes over the children's modules, tested over a
real socket (port 0) so the guard chain (_own_page / _authorized), the JSON-body parsing and the tuple
passthrough are all exercised, not just the modules underneath:

  POST /models/install/cancel   -> net_pool.cancel_job        (415 without JSON, 400 without an id, 404 unknown)
  GET  /stats/history           -> stats_history.history      (the Monitor's History card; bad ?hours= falls back)
  POST /wizard/build            -> wizard_build.start_build   (501 without a command - the wizard's fallback code)
  GET  /wizard/build/log        -> wizard_build.build_log     (delta tail; 404 while no build ever ran)
  GET  /wizard/build/<id>       -> wizard_build.job_view      (one job's snapshot)

Nothing writes the user's state: stats history goes through set_path(), the wizard's log folder through a
patched places.user_dir(), and ICARUS_WIZARD_BUILD is set and unset per test.  Run with the project venv:
    .venv/bin/python tools/test_wave_routes.py"""
import json
import os
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve import stats_history, wizard_build  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, NullEngine, Service, serve  # noqa: E402

TEMPLATE = ROOT / "serve" / "test_chat_template.jinja"
DONE_STATES = {"done", "complete", "completed", "ready", "ok"}   # the module's done family


def req(url, method="GET", body=None, content_type="application/json"):
    """-> (status, parsed json or {"raw": ...}).  HTTP errors never raise; a None content_type sends no header."""
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": content_type} if content_type else {}
    r = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw or b"{}")
            except ValueError:
                return resp.status, {"raw": raw[:200].decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        raw = e.read()
        e.close()
        try:
            return e.code, json.loads(raw or b"{}")
        except ValueError:
            return e.code, {"raw": raw[:200].decode("utf-8", "replace")}


def wait_for(url, want, tries=60, delay=0.25):
    """Poll GET url until body["state"] is in `want`; -> (status, last body)."""
    code, body = 0, {}
    for _ in range(tries):
        code, body = req(url)
        if code == 200 and str(body.get("state")) in want:
            return code, body
        time.sleep(delay)
    return code, body


class WaveRoutesCase(unittest.TestCase):
    """A real HTTP server (port 0) over a NullEngine shell."""

    @classmethod
    def setUpClass(cls):
        cls.svc = Service(NullEngine(), ByteTokenizer(), ChatTemplate(TEMPLATE), model_name="")
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.tmp = TemporaryDirectory(prefix="icarus-wave-routes-")
        self.addCleanup(self.tmp.cleanup)
        stats_history.set_path(Path(self.tmp.name) / "stats-history.json")   # injection beats $XESTRATA_STATS_HISTORY
        p = mock.patch("serve.places.user_dir", lambda kind: Path(self.tmp.name) / "state" / str(kind))
        p.start()
        self.addCleanup(p.stop)
        wizard_build._JOBS.clear()                                           # module state outlives one test
        self._env = os.environ.pop(wizard_build.ENV_CMD, None)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        if self._env is None:
            os.environ.pop(wizard_build.ENV_CMD, None)
        else:
            os.environ[wizard_build.ENV_CMD] = self._env

    # ---- POST /models/install/cancel -> net_pool.cancel_job

    def test_cancel_needs_json(self):
        code, _ = req(self.url + "/models/install/cancel", "POST", {}, content_type="text/plain")
        self.assertEqual(code, 415)

    def test_cancel_without_a_job_id(self):
        code, body = req(self.url + "/models/install/cancel", "POST", {})
        self.assertEqual(code, 400)
        self.assertIn("job", json.dumps(body))

    def test_cancel_unknown_job(self):
        code, body = req(self.url + "/models/install/cancel", "POST", {"job": "nope"})
        self.assertEqual(code, 404)
        self.assertIn("nope", json.dumps(body))

    # ---- GET /stats/history -> stats_history.history

    def test_stats_history_shape(self):
        code, body = req(self.url + "/stats/history")
        self.assertEqual(code, 200)
        for key in ("hours", "since", "now", "retention_s", "samples", "switches", "totals"):
            self.assertIn(key, body)
        self.assertEqual(body["samples"], [])

    def test_stats_history_bad_hours_falls_back(self):
        code, body = req(self.url + "/stats/history?hours=abc")
        self.assertEqual(code, 200)
        self.assertEqual(float(body.get("hours", -1)), 24.0)

    # ---- the first-run wizard's Build step

    def test_wizard_build_without_a_command(self):
        code, body = req(self.url + "/wizard/build", "POST", {"model": "x"})
        self.assertEqual(code, 501)
        self.assertIn(wizard_build.ENV_CMD, json.dumps(body))

    def test_wizard_build_needs_a_json_object(self):
        code, _ = req(self.url + "/wizard/build", "POST", [1, 2])
        self.assertEqual(code, 400)

    def test_wizard_build_log_without_a_job(self):
        code, _ = req(self.url + "/wizard/build/log")
        self.assertEqual(code, 404)

    def test_wizard_job_view_unknown(self):
        code, _ = req(self.url + "/wizard/build/deadbeef")
        self.assertEqual(code, 404)

    def test_wizard_build_full_cycle(self):
        os.environ[wizard_build.ENV_CMD] = "/bin/echo wizard-build-ok {model}"
        code, body = req(self.url + "/wizard/build", "POST", {"model": "test-model"})
        self.assertEqual(code, 200)
        jid = body.get("job")
        self.assertTrue(jid)
        code, body = wait_for(self.url + "/wizard/build/log?tail=50", DONE_STATES)
        self.assertEqual(code, 200)
        self.assertIn("wizard-build-ok test-model", "\n".join(body.get("lines") or []))
        code, snap = req(self.url + f"/wizard/build/{jid}")
        self.assertEqual(code, 200)
        self.assertEqual(snap.get("state"), body.get("state"))
        self.assertIn("wizard-build-ok test-model", "\n".join(snap.get("lines") or []))
        self.assertTrue(str(snap.get("log", "")).startswith(self.tmp.name))   # the log went to the temp dir

    def test_wizard_build_second_start_is_409(self):
        os.environ[wizard_build.ENV_CMD] = f"{sys.executable} -c 'import time; time.sleep(2)'"
        code, _ = req(self.url + "/wizard/build", "POST", {"model": "slow"})
        self.assertEqual(code, 200)
        code, body = req(self.url + "/wizard/build", "POST", {"model": "other"})
        self.assertEqual(code, 409)
        wait_for(self.url + "/wizard/build/log?tail=5", DONE_STATES)          # no thread outlives the test


if __name__ == "__main__":
    unittest.main(verbosity=2)