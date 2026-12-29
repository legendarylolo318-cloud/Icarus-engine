# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/test_first_choice.py - serve/first_choice.py and serve/engine_build.py against tmp config folders and
a fake engine dir: the decision file's states, the window's payload, the adoption job's command, and the
engine notice's built/not-built read.  Nothing here touches the live server (:8095) or ~/.config/xestrata."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import engine_build, first_choice  # noqa: E402


class FirstChoiceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.conf = Path(self._tmp.name) / "config"
        self.conf.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, d):
        (self.conf / "first-choice.json").write_text(json.dumps(d), encoding="utf-8")

    # ---- the decision file
    def test_read_missing_is_empty(self):
        self.assertEqual(first_choice.read(self.conf), {})

    def test_read_broken_is_empty(self):
        (self.conf / "first-choice.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(first_choice.read(self.conf), {})

    # ---- the window's payload
    def test_state_quiet_without_marker(self):
        s = first_choice.state(self.conf)
        self.assertTrue(s["ok"])
        self.assertFalse(s["pending"])
        self.assertIsNone(s["decision"])
        self.assertIsNone(s["previous"])
        self.assertTrue(s["setup_required"])

    def test_state_existing_model_config_needs_no_setup(self):
        (self.conf / "xestrata-test.json").write_text(
            json.dumps({"exe": "/engine", "args": []}), encoding="utf-8")
        s = first_choice.state(self.conf)
        self.assertFalse(s["setup_required"])

    def test_state_shared_settings_and_broken_config_are_not_installed(self):
        (self.conf / "xestrata-test.shared-settings.json").write_text(
            json.dumps({"exe": "/engine", "args": []}), encoding="utf-8")
        (self.conf / "xestrata-broken.json").write_text("{broken", encoding="utf-8")
        self.assertTrue(first_choice.state(self.conf)["setup_required"])

    def test_state_decision_prevents_auto_open_without_config(self):
        self._write({"decision": {"choice": "fresh", "at": 1.0}})
        self.assertFalse(first_choice.state(self.conf)["setup_required"])

    def test_state_pending_with_marker(self):
        self._write({"pending": {"path": "/x/xestrata-qwen-iq4_xxs.json", "model": "IQ4_XS"}})
        s = first_choice.state(self.conf)
        self.assertTrue(s["pending"])
        self.assertEqual(s["previous"]["model"], "IQ4_XS")

    def test_state_quiet_after_decision(self):
        self._write({"pending": {"path": "/x/x.json", "model": "IQ4_XS"},
                     "decision": {"choice": "existing", "at": 1.0}})
        s = first_choice.state(self.conf)
        self.assertFalse(s["pending"])
        self.assertEqual(s["decision"]["choice"], "existing")

    # ---- the decision
    def test_decide_records_and_validates(self):
        code, obj = first_choice.decide("existing", self.conf)
        self.assertEqual(code, 200)
        self.assertEqual(obj, {"ok": True, "choice": "existing"})
        self.assertEqual(first_choice.read(self.conf)["decision"]["choice"], "existing")
        code, obj = first_choice.decide("later", self.conf)
        self.assertEqual(code, 400)
        self.assertFalse(obj["ok"])
        # the bad choice changed nothing
        self.assertEqual(first_choice.read(self.conf)["decision"]["choice"], "existing")

    def test_decide_fresh_keeps_marker_for_audit(self):
        self._write({"pending": {"path": "/x/x.json", "model": "IQ4_XS"}})
        code, _ = first_choice.decide("fresh", self.conf)
        self.assertEqual(code, 200)
        d = first_choice.read(self.conf)
        self.assertEqual(d["decision"]["choice"], "fresh")
        self.assertIn("pending", d)               # the marker stays; the decision is what quietens the window

    # ---- the adoption job's command
    def test_adoption_argv_standard(self):
        self._write({"pending": {"path": "/x/xestrata-qwen-iq4_xxs.json", "model": "IQ4_XS",
                                 "family": "qwen", "context": 8192, "kv": "q4_0", "vision": "gpu"}})
        argv = first_choice.adoption_argv(self.conf)
        self.assertIsNotNone(argv)
        self.assertEqual(argv[:5], [sys.executable, str(first_choice.ROOT / "setup.py"),
                                    "--setup", "--yes", "--no-start"])
        self.assertIn("--family", argv)
        self.assertIn("qwen", argv)
        self.assertIn("--model", argv)
        self.assertIn("IQ4_XS", argv)
        self.assertIn("--context", argv)
        self.assertIn("8192", argv)
        self.assertIn("--kv", argv)
        self.assertIn("q4_0", argv)
        self.assertIn("--vision", argv)
        self.assertIn("gpu", argv)

    def test_adoption_argv_custom_uses_gguf(self):
        self._write({"pending": {"path": "/x/xestrata-custom-m.json", "model": "custom-m",
                                 "family": "custom", "files": ["/m/model-00001.gguf"]}})
        argv = first_choice.adoption_argv(self.conf)
        self.assertIsNotNone(argv)
        self.assertIn("--gguf", argv)
        self.assertIn("/m/model-00001.gguf", argv)
        self.assertNotIn("--family", argv)

    def test_adoption_argv_none_without_marker(self):
        self.assertIsNone(first_choice.adoption_argv(self.conf))

    def test_adoption_argv_incomplete_marker(self):
        self._write({"pending": {"path": "/x/x.json"}})
        self.assertIsNone(first_choice.adoption_argv(self.conf))


class EngineBuildTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.eng = Path(self._tmp.name) / "engine"
        self.eng.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_not_built_without_files(self):
        s = engine_build.status(self.eng)
        self.assertFalse(s["built"])
        self.assertIsNone(s["version"])
        self.assertIsNone(s["license"])

    def test_built_with_stamp_and_binary(self):
        exe = "icarus-engine.exe" if sys.platform == "win32" else "icarus-engine"
        (self.eng / "BUILD.json").write_text(json.dumps({"version": "0.2.25-1", "license": "contrib"}),
                                             encoding="utf-8")
        (self.eng / exe).write_text("", encoding="utf-8")
        s = engine_build.status(self.eng)
        self.assertTrue(s["built"])
        self.assertEqual(s["version"], "0.2.25-1")
        self.assertEqual(s["license"], "contrib")

    def test_windows_checks_exe_binary(self):
        (self.eng / "BUILD.json").write_text("{}", encoding="utf-8")
        (self.eng / "icarus-engine").write_text("", encoding="utf-8")
        with mock.patch.object(engine_build.sys, "platform", "win32"):
            self.assertFalse(engine_build.status(self.eng)["built"])
            (self.eng / "icarus-engine.exe").write_text("", encoding="utf-8")
            self.assertTrue(engine_build.status(self.eng)["built"])

    def test_stamp_alone_is_not_built(self):
        (self.eng / "BUILD.json").write_text("{}", encoding="utf-8")
        self.assertFalse(engine_build.status(self.eng)["built"])

    def test_broken_stamp_reads_as_unbuilt_details(self):
        exe = "icarus-engine.exe" if sys.platform == "win32" else "icarus-engine"
        (self.eng / "BUILD.json").write_text("{not json", encoding="utf-8")
        (self.eng / exe).write_text("", encoding="utf-8")
        s = engine_build.status(self.eng)
        self.assertTrue(s["built"])               # the files are there: the engine counts as built
        self.assertIsNone(s["version"])           # the details just read as unknown

    def test_build_argv(self):
        argv = engine_build.build_argv()
        self.assertEqual(argv[1:], [str(engine_build.ROOT / "setup.py"), "--engine-only", "--yes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
