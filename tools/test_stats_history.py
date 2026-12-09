# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/stats_history.py: the router-level stats history (per-model tok/s + the switch timeline).

Every test runs against a tmp state path injected with set_path() - no test touches the real
~/.local/state/xestrata, no test talks to the live server (:8095), and nothing is installed."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve import stats_history  # noqa: E402

DAY = 86400.0


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "state" / "stats-history.json"
        stats_history.set_path(self.path)
        self.addCleanup(stats_history.set_path, None)   # back to the default for the next test
        self.now = time.time()

    def raw(self):
        """The file as it stands, parsed - a test may inspect what is really on disk."""
        return json.loads(self.path.read_text(encoding="utf-8"))

    # -- the path ---------------------------------------------------------------

    def test_default_path_is_the_users_state_folder(self):
        """No injection and no env var: places.user_dir("state")/stats-history.json, and computing it
        touches no disk (the import and the call must have no side effects)."""
        stats_history.set_path(None)
        env = {"HOME": self.tmp.name}          # a clean home: no XDG vars, so the XDG defaults apply
        for var in ("XDG_STATE_HOME", "XESTRATA_STATS_HISTORY", "STRATA_STATS_HISTORY"):
            env.pop(var, None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(stats_history.state_path(),
                             Path(self.tmp.name) / ".local" / "state" / "xestrata" / "stats-history.json")
            self.assertFalse(stats_history.state_path().exists())

    def test_env_var_redirects(self):
        stats_history.set_path(None)
        env = {"XESTRATA_STATS_HISTORY": str(self.path)}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(stats_history.state_path(), self.path)

    # -- persistence ------------------------------------------------------------

    def test_round_trip(self):
        self.assertTrue(stats_history.record_usage("alpha", 100, 50, 2.0, at=self.now - 10))
        self.assertTrue(stats_history.record_usage("alpha", 200, 100, 4.0, at=self.now - 5))
        self.assertTrue(stats_history.record_switch("alpha", "beta", at=self.now - 1))
        h = stats_history.history(hours=24)
        self.assertEqual(len(h["samples"]), 2)
        self.assertEqual(len(h["switches"]), 1)
        self.assertEqual(h["switches"][0], {"at": self.now - 1, "from": "alpha", "to": "beta"})
        self.assertEqual(h["totals"]["alpha"], {"requests": 2, "prompt_tokens": 300,
                                                "completion_tokens": 150, "seconds": 6.0, "tok_s": 25.0})
        raw = self.raw()
        self.assertEqual(raw["v"], 1)
        self.assertEqual(len(raw["samples"]), 2)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)   # the state file stays private

    def test_survives_a_fresh_module_state(self):
        """A router swap re-execs the process: the new one has no memory and must read the file back."""
        stats_history.record_usage("alpha", 10, 5, 1.0, at=self.now)
        stats_history._doc = None                    # what a new process starts with
        stats_history._doc_sig = None
        h = stats_history.history(hours=24)
        self.assertEqual(len(h["samples"]), 1)
        self.assertEqual(h["samples"][0]["model"], "alpha")

    def test_clear(self):
        stats_history.record_usage("alpha", 1, 1, 1.0)
        stats_history.record_switch(None, "alpha")
        self.assertTrue(stats_history.clear())
        self.assertEqual(stats_history.history(hours=24)["samples"], [])
        self.assertEqual(stats_history.history(hours=24)["switches"], [])
        self.assertEqual(self.raw(), {"v": 1, "samples": [], "switches": []})

    def test_no_temp_file_left_behind(self):
        stats_history.record_usage("alpha", 1, 1, 1.0)
        leftovers = [p.name for p in self.path.parent.iterdir() if ".tmp." in p.name]
        self.assertEqual(leftovers, [])

    # -- retention --------------------------------------------------------------

    def test_age_cap_prunes_old_entries(self):
        stats_history.record_usage("old", 1, 1, 1.0, at=self.now - 8 * DAY)
        self.assertEqual(stats_history.history(hours=24 * 7)["samples"], [])   # a week is all that is kept
        stats_history.record_usage("new", 1, 1, 1.0, at=self.now)              # the next write prunes the file
        self.assertNotIn("old", [s["model"] for s in self.raw()["samples"]])

    def test_sample_cap_keeps_the_newest(self):
        with mock.patch.object(stats_history, "MAX_SAMPLES", 3):
            for i in range(5):
                self.assertTrue(stats_history.record_usage(f"m{i}", 1, 1, 1.0, at=self.now + i))
        self.assertEqual([s["model"] for s in self.raw()["samples"]], ["m2", "m3", "m4"])
        with mock.patch.object(stats_history, "MAX_SWITCHES", 2):
            for i in range(4):
                stats_history.record_switch(None, f"m{i}", at=self.now + i)
        self.assertEqual([s["to"] for s in self.raw()["switches"]], ["m2", "m3"])

    def test_history_window_and_clamp(self):
        stats_history.record_usage("recent", 1, 1, 1.0, at=self.now - 3600)
        stats_history.record_usage("older", 1, 1, 1.0, at=self.now - 30 * 3600)
        self.assertEqual([s["model"] for s in stats_history.history(hours=24)["samples"]], ["recent"])
        self.assertEqual(len(stats_history.history(hours=48)["samples"]), 2)
        self.assertEqual(stats_history.history(hours=-5)["hours"], 24.0)       # junk windows fall back
        self.assertEqual(stats_history.history(hours="abc")["hours"], 24.0)
        self.assertEqual(stats_history.history(hours=10 ** 9)["hours"], 7 * 24)  # clamped to the retention

    # -- timeline ordering ------------------------------------------------------

    def test_entries_come_back_oldest_first(self):
        """Samples and switches recorded out of order (a slow request finishing after a later one) are
        sorted by time in the answer, so the chart and the timeline read left to right."""
        for at, model in ((self.now - 30, "b"), (self.now - 60, "a"), (self.now - 10, "c")):
            stats_history.record_usage(model, 1, 1, 1.0, at=at)
        stats_history.record_switch("b", "c", at=self.now - 5)
        stats_history.record_switch("a", "b", at=self.now - 40)
        self.assertEqual([s["model"] for s in stats_history.history(24)["samples"]], ["a", "b", "c"])
        self.assertEqual([s["from"] for s in stats_history.history(24)["switches"]], ["a", "b"])

    # -- degradation --------------------------------------------------------------

    def test_corrupt_file_degrades_to_empty(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("{ this is not json", encoding="utf-8")
        h = stats_history.history(hours=24)
        self.assertEqual((h["samples"], h["switches"], h["totals"]), ([], [], {}))
        self.assertTrue(stats_history.record_usage("alpha", 1, 1, 1.0))   # and it records over the rubble
        self.assertEqual(len(stats_history.history(24)["samples"]), 1)
        self.assertEqual(self.raw()["v"], 1)

    def test_wrong_shape_degrades_row_by_row(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"v": 1, "samples": "nope",
                                         "switches": [{"at": "x", "to": "m"}, {"at": self.now,
                                                                              "from": None, "to": "ok"},
                                                      "junk", {"at": self.now, "to": ""}]}),
                             encoding="utf-8")
        h = stats_history.history(hours=24)
        self.assertEqual(h["samples"], [])
        self.assertEqual([s["to"] for s in h["switches"]], ["ok"])
        self.path.write_text(json.dumps({"v": 2, "samples": []}), encoding="utf-8")
        self.assertEqual(stats_history.history(24)["samples"], [])         # another version's file: empty

    def test_bad_input_never_raises(self):
        self.assertFalse(stats_history.record_usage("", 1, 1, 1.0))        # nothing to attribute it to
        self.assertFalse(stats_history.record_usage(None, 1, 1, 1.0))
        self.assertFalse(stats_history.record_switch("a", "  "))
        self.assertTrue(stats_history.record_switch(None, "first"))        # a shell's first load: no "from"
        self.assertTrue(stats_history.record_usage("m", "junk", -5, "junk"))   # clamped, still recorded
        s = stats_history.history(24)["samples"][0]
        self.assertEqual((s["prompt_tokens"], s["completion_tokens"], s["seconds"]), (0, 0, 0.0))
        self.assertTrue(stats_history.record_usage("m" * 300, 1, 1, 1.0))
        self.assertLessEqual(len(stats_history.history(24)["samples"][-1]["model"]),
                             stats_history.MAX_MODEL_LEN)

    def test_history_never_raises_even_if_the_disk_does(self):
        with mock.patch.object(stats_history, "_document", side_effect=OSError("disk gone")):
            h = stats_history.history(hours=24)
        self.assertEqual((h["samples"], h["switches"]), ([], []))
        # an unwritable destination (a regular file where the state folder should be): the record
        # reports False instead of raising - _save's own OSError catch, exercised for real
        blocker = Path(self.tmp.name) / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        stats_history.set_path(blocker / "stats-history.json")
        self.assertFalse(stats_history.record_usage("alpha", 1, 1, 1.0))
        self.assertFalse(stats_history.record_switch("a", "b"))
        self.assertFalse(stats_history.clear())
        self.assertEqual(stats_history.history(hours=24)["samples"], [])

    # -- concurrency --------------------------------------------------------------

    def test_concurrent_writers_lose_nothing(self):
        """The server is a ThreadingHTTPServer: request threads record while the page polls history().
        Eight writers x 25 samples must all land, and the file must stay valid JSON throughout."""
        errors = []

        def writer(k):
            try:
                for i in range(25):
                    stats_history.record_usage(f"m{k}", 10, 5, 1.0, at=self.now + i)
            except Exception as e:                                          # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        h = stats_history.history(hours=24)
        self.assertEqual(len(h["samples"]), 200)
        self.assertEqual(len(h["totals"]), 8)
        self.assertEqual({m: t["requests"] for m, t in h["totals"].items()},
                         {f"m{k}": 25 for k in range(8)})
        self.raw()                                                          # the file parses


if __name__ == "__main__":
    unittest.main(verbosity=2)
