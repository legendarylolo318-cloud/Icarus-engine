# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/lb_control.py: the Monitor's Reverse-proxy card.  The config file, the systemctl calls and the
load balancer's control API are all faked or pointed at loopback: nothing here stops or starts a real
service, and every socket is on 127.0.0.1 with an ephemeral port."""
import json
import os
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from serve import lb_control


class FakeCpl:
    def __init__(self, rc=0, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


class FakeRun:
    """Stands in for subprocess.run: answers is-active from `active` and flips it on start/stop."""

    def __init__(self, active=False, rc=0, err=""):
        self.active, self.rc, self.err, self.cmds = active, rc, err, []

    def __call__(self, args, **kw):
        args = list(args)
        self.cmds.append(args)
        if "is-active" in args:
            return FakeCpl(0, "active\n" if self.active else "inactive\n")
        if len(args) > 2 and args[2] in ("start", "stop"):
            if self.rc == 0:
                self.active = args[2] == "start"
            return FakeCpl(self.rc, "", self.err)
        return FakeCpl(1, "", "unexpected")


class CtlHandler(BaseHTTPRequestHandler):
    payload = {"listen": "127.0.0.1:0", "mode": "least-connections", "uptime_s": 1.0, "backends": []}

    def do_GET(self):
        if self.path == "/status":
            body = json.dumps(type(self).payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, *args):
        pass


def free_port():
    """A port nothing is listening on: bind it, take the number, close it.  Loopback, so the race is a
    formality - a stray connect in that window would only make a probe fail, which the tests allow for."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class LbControlTest(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.get("ICARUS_LB_CONFIG")
        self._run, self._sleep = lb_control._run, lb_control._sleep
        lb_control._sleep = lambda s: None
        fd, self.cfg_path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.unlink(self.cfg_path)                      # start missing: most tests write their own config
        os.environ["ICARUS_LB_CONFIG"] = self.cfg_path

    def tearDown(self):
        lb_control._run, lb_control._sleep = self._run, self._sleep
        if self._env is None:
            os.environ.pop("ICARUS_LB_CONFIG", None)
        else:
            os.environ["ICARUS_LB_CONFIG"] = self._env
        try:
            os.unlink(self.cfg_path)
        except OSError:
            pass

    def write_cfg(self, **over):
        cfg = {"listen": {"host": "127.0.0.1", "port": 8096}, "backends": [],
               "control": {"host": "127.0.0.1", "port": free_port()}, "mode": "least-connections"}
        cfg.update(over)
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

    # -- the config file --------------------------------------------------------------------------

    def test_missing_config_falls_back_to_defaults(self):
        cfg = lb_control.read_config()
        self.assertEqual(cfg["listen"], {"host": "127.0.0.1", "port": 8096})
        self.assertEqual(cfg["backends"], [])

    def test_malformed_config_falls_back_to_defaults(self):
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertEqual(lb_control.read_config()["backends"], [])

    def test_config_keeps_good_backends_drops_bad_ones(self):
        self.write_cfg(backends=[["10.0.0.1", 8095], "bad", ["10.0.0.2"], ["10.0.0.3", "x"]])
        self.assertEqual(lb_control.read_config()["backends"], [["10.0.0.1", 8095]])

    # -- GET /lb/status ---------------------------------------------------------------------------

    def test_status_with_service_down_probes_backends(self):
        live = socket.socket()
        live.bind(("127.0.0.1", 0))
        live.listen(1)
        self.addCleanup(live.close)
        dead = free_port()
        self.write_cfg(backends=[["127.0.0.1", live.getsockname()[1]], ["127.0.0.1", dead]])
        lb_control._run = FakeRun(active=False)
        st = lb_control.status()
        self.assertFalse(st["enabled"])
        self.assertEqual(st["service"], "inactive")
        self.assertEqual(st["listen"], "127.0.0.1:8096")
        self.assertEqual([b["host"] for b in st["backends"]],
                         [f"127.0.0.1:{live.getsockname()[1]}", f"127.0.0.1:{dead}"])
        self.assertTrue(st["backends"][0]["ok"])
        self.assertFalse(st["backends"][1]["ok"])
        self.assertTrue(all(b["connections"] is None for b in st["backends"]))
        self.assertIsNone(st["slots"])                # no svc: the engine's slot count is unknown
        self.assertEqual(st["pcs"], 2)
        self.assertIsNone(st["pool_ceiling"])

    def test_status_slots_and_ceiling_come_from_the_engine(self):
        self.write_cfg()
        lb_control._run = FakeRun(active=False)

        class Svc:
            batch = 3

        st = lb_control.status(Svc())
        self.assertEqual(st["slots"], 3)
        self.assertEqual(st["pool_ceiling"], 3 * st["pcs"] if st["pcs"] else None)

        class Idle:
            batch = 0

        self.assertEqual(lb_control.status(Idle())["slots"], None)

        class Eng:
            batch = 3

        class SvcLike:                       # the real Service: no .batch of its own, the engine has it
            engine = Eng()

        st = lb_control.status(SvcLike())
        self.assertEqual(st["slots"], 3)
        self.assertEqual(st["pool_ceiling"], 3 * st["pcs"] if st["pcs"] else None)

        class DeadEng:
            batch = 0

        class SvcDead:
            engine = DeadEng()

        self.assertEqual(lb_control.status(SvcDead())["slots"], None)

    def test_status_prefers_the_control_plane_when_active(self):
        CtlHandler.payload = {"listen": "127.0.0.1:8096", "mode": "least-connections", "uptime_s": 2.0,
                              "backends": [{"host": "127.0.0.1", "port": 1, "connections": 4, "ok": True}]}
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), CtlHandler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        self.write_cfg(control={"host": "127.0.0.1", "port": httpd.server_address[1]},
                       backends=[["10.255.255.1", 9]])        # unreachable on purpose: the control API wins
        lb_control._run = FakeRun(active=True)
        st = lb_control.status()
        self.assertTrue(st["enabled"])
        self.assertEqual(st["service"], "active")
        self.assertEqual(st["backends"], [{"host": "127.0.0.1:1", "connections": 4, "ok": True}])

    def test_service_state_unknown_when_systemctl_does_not_run(self):
        def boom(*args, **kw):
            raise FileNotFoundError("systemctl")
        lb_control._run = boom
        self.assertEqual(lb_control.service_state(), "unknown")

    # -- POST /lb/enable --------------------------------------------------------------------------

    def test_enable_start_and_stop(self):
        self.write_cfg()
        run = FakeRun(active=False)
        lb_control._run = run
        code, obj = lb_control.enable({"enabled": True})
        self.assertEqual((code, obj["ok"], obj["enabled"], obj["service"]), (200, True, True, "active"))
        self.assertIn(["systemctl", "--user", "start", "icarus-lb.service"], run.cmds)
        code, obj = lb_control.enable({"enabled": False})
        self.assertEqual((code, obj["ok"], obj["enabled"], obj["service"]), (200, True, False, "inactive"))
        self.assertIn(["systemctl", "--user", "stop", "icarus-lb.service"], run.cmds)

    def test_enable_rejects_anything_but_a_bool(self):
        self.write_cfg()
        lb_control._run = FakeRun()
        for bad in ({}, {"enabled": "yes"}, {"enabled": 1}, {"enabled": None}, [], "x"):
            code, obj = lb_control.enable(bad)
            self.assertEqual(code, 400, bad)
            self.assertIn("message", obj["error"])

    def test_enable_reports_systemctl_failure(self):
        self.write_cfg()
        lb_control._run = FakeRun(rc=1, err="Failed to stop icarus-lb.service: Unit icarus-lb.service not loaded.")
        code, obj = lb_control.enable({"enabled": False})
        self.assertEqual(code, 502)
        self.assertIn("not loaded", obj["error"]["message"])

    def test_enable_reports_a_state_that_did_not_take(self):
        self.write_cfg()

        class Stubborn(FakeRun):
            def __call__(self, args, **kw):        # start exits 0 but the unit never becomes active
                if "is-active" not in args:
                    return FakeCpl(0, "")
                return FakeCpl(0, "failed\n")

        lb_control._run = Stubborn()
        code, obj = lb_control.enable({"enabled": True})
        self.assertEqual(code, 502)
        self.assertIn("failed", obj["error"]["message"])


if __name__ == "__main__":
    unittest.main()
