# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/net_pairs.py's service(): the helper service on/off the Monitor's This-PC row and the pairing-code
card drive - the same net_helper.turn_on/turn_off calls setup.py --helper on|off makes, minus the compile.
Everything here is faked: no systemd, no service started, no real sleep.  The worker binary's existence is a
tmp file, and _ROOT points at a tmp tree so the BUILD.json read is a test of ours, not of this repo."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import net_helper, net_pairs


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="net-pairs-test-"))
        self.worker = self.tmp / "icarus-net-worker"
        self.worker.write_text("#!/bin/sh\n", encoding="utf-8")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        root = mock.patch.object(net_pairs, "_ROOT", self.tmp)
        root.start()
        self.addCleanup(root.stop)

    def binaries(self, worker=None):
        return mock.patch.object(net_pairs, "_binaries",
                                 return_value=(self.tmp / "icarus-engine", worker or self.worker, {}))

    def test_a_missing_action_is_a_400(self):
        for body in ({}, {"action": ""}, {"action": "restart"}, {"action": 7}):
            code, obj = net_pairs.service(body)
            self.assertEqual(code, 400, body)
            self.assertIn('"on"', obj["error"]["message"])

    def test_off_stops_the_service(self):
        with mock.patch.object(net_helper, "turn_off", return_value="") as off:
            code, obj = net_pairs.service({"action": "off"})
        self.assertEqual((code, obj["ok"], obj["on"]), (200, True, False))
        off.assert_called_once_with()
        self.assertIn("no helper", obj["note"])

    def test_off_that_fails_says_why(self):
        with mock.patch.object(net_helper, "turn_off", return_value="systemctl --user disable: boom"):
            code, obj = net_pairs.service({"action": "off"})
        self.assertEqual(code, 502)
        self.assertIn("boom", obj["error"]["message"])

    def test_on_without_the_worker_binary_names_the_console_step(self):
        with self.binaries(worker=self.tmp / "gone"):
            code, obj = net_pairs.service({"action": "on"})
        self.assertEqual(code, 409)
        self.assertIn("setup.py --helper on", obj["error"]["message"])

    def test_on_uses_the_binary_and_reports_the_service(self):
        with self.binaries(), \
                mock.patch.object(net_helper, "turn_on", return_value="") as on, \
                mock.patch.object(net_helper, "is_on", return_value=True), \
                mock.patch.object(net_pairs.time, "sleep") as sleep:
            code, obj = net_pairs.service({"action": "on"})
        self.assertEqual((code, obj["ok"], obj["on"]), (200, True, True))
        self.assertEqual(obj["port"], net_helper.PORT)
        on.assert_called_once()
        exe, lib_dirs, args = on.call_args[0]
        self.assertEqual(exe, self.worker)
        self.assertEqual(lib_dirs, [])            # no engine/BUILD.json under the tmp _ROOT
        self.assertEqual(args, net_helper.worker_args())
        sleep.assert_called_once()                # the wait setup.py does before reporting the truth

    def test_on_whose_service_does_not_come_up_is_a_502(self):
        with self.binaries(), \
                mock.patch.object(net_helper, "turn_on", return_value=""), \
                mock.patch.object(net_helper, "is_on", return_value=False), \
                mock.patch.object(net_pairs.time, "sleep"):
            code, obj = net_pairs.service({"action": "on"})
        self.assertEqual(code, 502)
        self.assertFalse(obj["ok"])
        self.assertIn("not running", obj["note"])

    def test_on_that_systemd_refuses_says_why(self):
        with self.binaries(), \
                mock.patch.object(net_helper, "turn_on", return_value="systemctl --user enable: boom"):
            code, obj = net_pairs.service({"action": "on"})
        self.assertEqual(code, 502)
        self.assertIn("boom", obj["error"]["message"])

    def test_on_reads_lib_dirs_from_build_json(self):
        eng = self.tmp / "engine"
        eng.mkdir()
        (eng / "BUILD.json").write_text(json.dumps({"lib_dirs": ["/opt/libs"]}), encoding="utf-8")
        with self.binaries(), \
                mock.patch.object(net_helper, "turn_on", return_value="") as on, \
                mock.patch.object(net_helper, "is_on", return_value=True), \
                mock.patch.object(net_pairs.time, "sleep"):
            code, _ = net_pairs.service({"action": "on"})
        self.assertEqual(code, 200)
        self.assertEqual(on.call_args[0][1], ["/opt/libs"])


class PairCodeTest(unittest.TestCase):
    """GET /helpers/pair-code: the worker's hyphenated code (the format the current binary prints) is what the
    card must show - an older build's regex wanted 8+ unbroken alphanumerics and answered the worker's hint line
    instead, which read like a command to run rather than an explanation."""

    WORKER_OUT = ("Pairing code, good for one host within 10 minutes:\n"
                  "\n"
                  "  3NJ9-K5PV-XCVY-35ZM-FKST-9QNW-SF\n"
                  "\n"
                  "On the host: icarus-engine --net-pair THIS_MACHINE:PORT, with the worker running here.  "
                  "Whoever has the code can pair: do not send it over the network you are protecting.\n")

    def setUp(self):
        self.saved = net_pairs._last_code_at
        net_pairs._last_code_at = 0.0
        self.addCleanup(setattr, net_pairs, "_last_code_at", self.saved)

    def code(self, result, is_on=True, address="192.168.1.101"):
        with mock.patch.object(net_helper, "is_on", return_value=is_on), \
                mock.patch.object(net_pairs, "_binaries",
                                  return_value=(Path("/x/icarus-engine"), Path("/x/icarus-net-worker"), {})), \
                mock.patch.object(net_pairs, "_local_address", return_value=address), \
                mock.patch.object(net_pairs, "_run", return_value=result):
            return net_pairs.pair_code()

    @staticmethod
    def result(rc=0, stdout="", stderr=""):
        return mock.Mock(returncode=rc, stdout=stdout, stderr=stderr)

    def test_a_hyphenated_code_is_the_code_shown(self):
        code, obj = self.code(self.result(stdout=self.WORKER_OUT))
        self.assertEqual(code, 200)
        self.assertEqual(obj["code"], "3NJ9-K5PV-XCVY-35ZM-FKST-9QNW-SF")
        self.assertEqual(obj["address"], "192.168.1.101:5555")
        self.assertEqual(obj["command"], "icarus-engine --net-pair 192.168.1.101:5555")
        self.assertEqual(obj["expires_in"], 600)
        self.assertIn("Helper PC > Pair", obj["note"])

    def test_the_service_off_is_a_409_naming_the_console_step(self):
        code, obj = self.code(self.result(stdout=self.WORKER_OUT), is_on=False)
        self.assertEqual(code, 409)
        self.assertIn("setup.py --helper on", obj["error"]["message"])

    def test_a_worker_that_ran_but_showed_no_code_says_the_format_changed(self):
        # the hint line alone must not become the message: it reads like a command to run
        code, obj = self.code(self.result(stdout="On the host: icarus-engine --net-pair THIS_MACHINE:PORT\n"))
        self.assertEqual(code, 502)
        self.assertIn("recognises", obj["error"]["message"])

    def test_a_worker_that_failed_says_why(self):
        code, obj = self.code(self.result(rc=1, stderr="boom\n"))
        self.assertEqual(code, 502)
        self.assertIn("boom", obj["error"]["message"])

    def test_a_second_code_inside_the_rate_gap_is_a_429(self):
        first, _ = self.code(self.result(stdout=self.WORKER_OUT))
        self.assertEqual(first, 200)
        second, obj = self.code(self.result(stdout=self.WORKER_OUT))
        self.assertEqual(second, 429)
        self.assertIn("ten minutes", obj["error"]["message"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
