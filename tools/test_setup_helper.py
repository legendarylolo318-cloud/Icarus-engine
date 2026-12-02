# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for a helper PC in setup (--helper, --net-helper, --pair-helper; serve/net_helper.py).  No service is made and no
engine is run.

    python -m unittest tools.test_setup_helper
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from serve import net_helper  # noqa: E402


def done(rc: int, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], rc, out, err)


class Addresses(unittest.TestCase):
    def test_host_and_port(self):
        self.assertEqual(("pc", 5555), net_helper.split_address("pc"))
        self.assertEqual(("192.168.1.2", 6000), net_helper.split_address(" 192.168.1.2:6000 "))
        for bad in ("", ":5555", "pc:", "pc:0", "pc:70000", "pc:x", "fe80::1"):
            self.assertIsNone(net_helper.split_address(bad), bad)

    def test_the_engine_arguments(self):
        args = ["--kv", "int8", "--net-experts", "old:1", "--net-experts-insecure", "--draft", "off"]
        net_helper.set_host_args(args, "pc", False)
        self.assertEqual(["--kv", "int8", "--draft", "off", "--net-experts", "pc:5555"], args)
        net_helper.set_host_args(args, "pc:7", True)
        self.assertEqual(["--net-experts", "pc:7", "--net-experts-insecure"], args[-3:])
        net_helper.set_host_args(args, "no", True)
        self.assertEqual(["--kv", "int8", "--draft", "off"], args)

    def test_the_option_takes_what_the_code_takes(self):
        for good in ("no", "pc", "pc.local:5555", "10.0.0.2"):
            self.assertIsNone(setup.option_problem("net-helper", good), good)
        for bad in ("pc; rm", "a b", "pc:123456", "fe80::1"):
            self.assertIsNotNone(setup.option_problem("net-helper", bad), bad)


class Service(unittest.TestCase):
    def test_the_unit(self):
        t = net_helper.unit_text(Path('/opt/x y/100%/$a"b/xestrata-net-worker'), ["/l 1", "/l2"],
                                 net_helper.worker_args(allow="10.0.0.2"))
        self.assertIn('ExecStart="/opt/x y/100%%/$$a\\"b/xestrata-net-worker" "--port" "5555" "--gpu-experts" "auto" '
                      '"--allow" "10.0.0.2"\n', t)
        self.assertIn('Environment="LD_LIBRARY_PATH=/l 1:/l2"\n', t)
        self.assertNotIn("--insecure", t)
        self.assertNotIn("Environment", net_helper.unit_text(Path("/x"), [], []))

    def test_on_and_off(self):
        calls: list = []
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"XDG_CONFIG_HOME": d}), \
                mock.patch.object(net_helper, "systemctl", side_effect=lambda *a: calls.append(a) or done(0)):
            self.assertEqual("", net_helper.turn_on(Path("/x"), [], []))
            self.assertTrue(net_helper.unit_path().exists())
            self.assertEqual([("daemon-reload",), ("enable", net_helper.UNIT), ("restart", net_helper.UNIT)], calls)
            self.assertEqual("", net_helper.turn_off())
            self.assertFalse(net_helper.unit_path().exists())
            self.assertEqual("", net_helper.turn_off())                    # nothing there: nothing to do

    def test_a_failed_step_is_said(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"XDG_CONFIG_HOME": d}), \
                mock.patch.object(net_helper, "systemctl", return_value=done(1, "", "no bus")):
            self.assertIn("no bus", net_helper.turn_on(Path("/x"), [], []))

    def test_the_firewall_commands_are_only_said(self):
        def run(cmd, **kw):
            self.assertNotEqual("sudo", cmd[0])
            return done(0, "active\n" if cmd[-1] == "firewalld" else "inactive\n")
        with mock.patch.object(net_helper.subprocess, "run", side_effect=run):
            self.assertIn("sudo firewall-cmd --add-port=5555/tcp --permanent", net_helper.firewall_note())


class Pairing(unittest.TestCase):
    def pair(self, results: list, code: str = "", yes: bool = False):
        runs: list = []

        def run(cmd, **kw):
            runs.append((cmd[1:], kw.get("input")))
            return results[len(runs) - 1]
        with mock.patch.object(setup.subprocess, "run", side_effect=run), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ask", return_value=code):
            return setup.pair_helper(Path("/eng"), [], "pc", yes), runs

    def test_paired_already(self):
        got, runs = self.pair([done(0)])
        self.assertTrue(got)
        self.assertEqual([(["--net-check", "pc:5555"], None)], runs)

    def test_the_code_goes_to_the_engine_on_its_input(self):
        got, runs = self.pair([done(3, "not paired"), done(0)], code="ABCD-EFGH")
        self.assertTrue(got)
        self.assertEqual((["--net-pair", "pc:5555"], "ABCD-EFGH\n"), runs[1])     # never on a command line

    def test_no_answer_and_no_code(self):
        self.assertFalse(self.pair([done(4, "no answer")])[0])
        self.assertFalse(self.pair([done(3)])[0])
        got, runs = self.pair([done(3)], code="X", yes=True)                       # --yes asks nothing
        self.assertFalse(got)
        self.assertEqual(1, len(runs))

    def test_the_config(self):
        a = types.SimpleNamespace(net_helper="pc", net_helper_insecure=False, yes=True)
        with mock.patch.object(setup, "pair_helper") as p:
            self.assertEqual(["--net-experts", "pc:5555"], setup.net_helper_args(a, Path("/e"), []))
            p.assert_called_once()
            a.net_helper_insecure = True
            self.assertEqual(["--net-experts", "pc:5555", "--net-experts-insecure"], setup.net_helper_args(a, Path("/e"), []))
            p.assert_called_once()                                                 # nothing to pair
            a.net_helper = "no"
            self.assertEqual([], setup.net_helper_args(a, Path("/e"), []))


if __name__ == "__main__":
    unittest.main()
