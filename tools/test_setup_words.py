# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for setup.py's command words (icarus change, add, helper, connect, share, help): each stands for the options
it replaces, and the options keep working.  No GPU, no downloads, no prompts.

    python -m unittest tools.test_setup_words
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class Words(unittest.TestCase):
    def test_words(self):
        x = setup.expand_words
        self.assertEqual(x(["setup"]), ["--setup"])
        self.assertEqual(x(["change"]), ["--setup"])
        self.assertEqual(x(["add", "m.gguf", "--name", "n"]), ["--setup", "--gguf", "m.gguf", "--name", "n"])
        self.assertEqual(x(["inspect", "m.gguf"]), ["--inspect", "m.gguf"])
        self.assertEqual(x(["pair"]), ["--pair-helper", "find"])
        self.assertEqual(x(["pair", "10.0.0.2"]), ["--pair-helper", "10.0.0.2"])
        self.assertEqual(x(["connect"]), ["--setup", "--net-helper", "find"])
        self.assertEqual(x(["connect", "--yes"]), ["--setup", "--net-helper", "find", "--yes"])
        self.assertEqual(x(["connect", "10.0.0.2"]), ["--setup", "--net-helper", "10.0.0.2"])
        self.assertEqual(x(["share"]), ["--host", "0.0.0.0", "--api-key", "auto"])
        self.assertEqual(x(["check"]), ["--check"])
        self.assertEqual(x(["bench"]), ["--bench"])
        self.assertEqual(x(["calibrate"]), ["--calibrate"])
        self.assertEqual(x(["remove-data"]), ["--remove-data"])
        self.assertEqual(x(["helper"]), ["--helper", "start"])
        for w in ("on", "off", "status", "pair"):
            self.assertEqual(x(["helper", w]), ["--helper", w])
        self.assertEqual(x(["helper", "start"]), ["--helper", "on"])
        self.assertEqual(x(["helper", "stop"]), ["--helper", "off"])

    def test_options_and_other_words_pass(self):
        for argv in ([], ["--setup"], ["chat"], ["--helper", "on"], ["--gguf", "a.gguf"]):
            self.assertEqual(setup.expand_words(list(argv)), argv)

    def test_add_without_file(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as e:
            setup.expand_words(["add"])
        self.assertEqual(e.exception.code, 2)

    def test_inspect_without_file(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as e:
            setup.expand_words(["inspect"])
        self.assertEqual(e.exception.code, 2)

    def test_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            setup.expand_words(["help"])
        self.assertEqual(e.exception.code, 0)
        for w in ("setup", "add FILE", "inspect FILE", "helper", "pair", "connect", "share", "check", "bench", "calibrate", "remove-data"):
            self.assertIn(w, out.getvalue())

    def test_share_key(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "xestrata-m.json"
            cfg.write_text(json.dumps({"api_key": "kept,second"}))
            with mock.patch.object(setup, "installed_configs", return_value=[cfg]):
                self.assertEqual(setup.share_key(), "kept")
            with mock.patch.object(setup, "installed_configs", return_value=[]):
                self.assertGreaterEqual(len(setup.share_key()), 24)


class Command(unittest.TestCase):
    def test_wrapper(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Path, "home", return_value=Path(d)), \
                mock.patch.object(setup, "PACKAGED", None), \
                mock.patch.object(setup.shutil, "which", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            setup.install_command()
            link = Path(d) / ".local" / "bin" / "icarus"
            self.assertIn(str(setup.ROOT / "setup.sh"), link.read_text())
            self.assertTrue(setup._own_command())
            link.write_text("#!/bin/sh\nexec something-else\n")      # someone else's icarus stays
            setup.install_command()
            self.assertNotIn("setup.sh", link.read_text())


if __name__ == "__main__":
    unittest.main()
