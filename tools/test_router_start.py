# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Router-mode start (ROUTER-MODE-plan step 3): setup.py's no-flag path.

Covers router_config()'s carry-over rules, start_router()'s command shape and its already-running attach, that
router.json is never mistaken for a model config, and that a clean install's no-flag start comes up as the shell
(the CLI's four questions belong to --setup/--model; the web UI's first-run wizard installs the first model).  subprocess.call, server_on_port, systemd_service_active
and webbrowser.open are stubbed: nothing is started, no port is probed, no config outside a tmp dir is written -
the live server on 8095 is never touched.

Run with the project venv (setup.py imports the serve package at module level):
    .venv/bin/python tools/test_router_start.py
"""
import io
import json
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402  (import is safe: the __main__ guard holds, no side effects)


def make_model_cfg(conf: Path, name="xestrata-alpha.json", **over) -> Path:
    """A minimal valid model config (model_config() wants "exe" + an "args" list)."""
    cfg = {"exe": "/x/icarus-engine", "args": ["--m", "/x.gguf"], "host": "0.0.0.0", "port": 8095,
           "model_name": "alpha"}
    cfg.update(over)
    p = conf / name
    p.write_text(json.dumps(cfg))
    return p


class ConfCase(unittest.TestCase):
    """CONF pointed at a tmp dir, so no test writes into the user's config folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conf = Path(self.tmp.name)
        self._conf = setup.CONF
        setup.CONF = self.conf

    def tearDown(self):
        setup.CONF = self._conf
        self.tmp.cleanup()

class RouterConfigCase(ConfCase):
    def test_carries_host_port_and_key_from_the_latest_model(self):
        model = make_model_cfg(self.conf, api_key="xyzzy")
        path, cfg = setup.router_config([model], None, None, None, None)
        self.assertEqual(path, self.conf / "router.json")
        self.assertTrue(cfg["router"])
        self.assertEqual(cfg["host"], "0.0.0.0")     # the LB on another PC must be able to reach it
        self.assertEqual(cfg["port"], 8095)
        self.assertEqual(cfg["api_key"], "xyzzy")
        self.assertNotIn("open_browser", cfg)        # nothing to carry: the flag was not given
        self.assertEqual(json.loads(path.read_text()), cfg)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)   # #33: it can hold the key

    def test_flags_win_over_the_saved_model(self):
        model = make_model_cfg(self.conf, host="0.0.0.0", port=8095, api_key="xyzzy")
        _, cfg = setup.router_config([model], 9100, "127.0.0.1", "k2", False)
        self.assertEqual((cfg["host"], cfg["port"], cfg["api_key"], cfg["open_browser"]),
                         ("127.0.0.1", 9100, "k2", False))

    def test_defaults_without_any_model_config(self):
        _, cfg = setup.router_config([], None, None, None, None)
        self.assertEqual(cfg, {"router": True, "host": "127.0.0.1", "port": 8095})

    def test_browser_flag_and_carry_over(self):
        model = make_model_cfg(self.conf, open_browser=False)
        _, cfg = setup.router_config([model], None, None, None, None)
        self.assertIs(cfg["open_browser"], False)    # the saved choice survives
        _, cfg = setup.router_config([model], None, None, None, True)
        self.assertIs(cfg["open_browser"], True)     # the flag wins

    def test_the_saved_model_itself_is_not_carried_over(self):
        model = make_model_cfg(self.conf, model_name="alpha", tokenizer="/x/tok", parallel=3)
        _, cfg = setup.router_config([model], None, None, None, None)
        for key in ("model_name", "tokenizer", "parallel", "exe", "args"):
            self.assertNotIn(key, cfg)

    def test_router_json_is_not_a_model_config(self):
        model = make_model_cfg(self.conf)
        setup.router_config([model], None, None, None, None)
        self.assertEqual(setup.model_config_files(self.conf), [model])   # the glob is xestrata-*
        with redirect_stdout(io.StringIO()):
            self.assertFalse(setup.model_config(self.conf / "router.json"))
        self.assertEqual(setup.installed_configs(), [model])


class StartRouterCase(ConfCase):
    def setUp(self):
        super().setUp()
        make_model_cfg(self.conf)
        self.have = [self.conf / "xestrata-alpha.json"]
        self.calls = []
        self._patch = mock.patch("subprocess.call",
                                 side_effect=lambda cmd, **kw: self.calls.append(list(cmd)) or 0)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def _start(self, **kw):
        with mock.patch.object(setup, "server_on_port", return_value=None), \
             mock.patch.object(setup, "systemd_service_active", return_value=False), \
             mock.patch("webbrowser.open", return_value=True), \
             redirect_stdout(io.StringIO()):
            return setup.start_router(self.have, **kw)

    def test_builds_the_shell_command(self):
        self.assertEqual(self._start(), 0)
        self.assertEqual(len(self.calls), 1)
        cmd = self.calls[0]
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[1], str(ROOT / "serve" / "server.py"))
        self.assertEqual(cmd[2:4], ["--engine", "xestrata"])
        self.assertEqual(cmd[4:6], ["--config", str(self.conf / "router.json")])
        self.assertEqual(cmd[6:8], ["--port", "8095"])
        self.assertEqual(cmd[8:10], ["--host", "0.0.0.0"])
        self.assertIn("--open", cmd)                  # browser default: open it
        cfg = json.loads((self.conf / "router.json").read_text())
        self.assertEqual((cfg["router"], cfg["host"], cfg["port"]), (True, "0.0.0.0", 8095))

    def test_host_flag_is_passed_on_argv_for_router_swap(self):
        self._start(host="0.0.0.0")
        cmd = self.calls[0]
        i = cmd.index("--host")
        self.assertEqual(cmd[i + 1], "0.0.0.0")

    def test_port_and_no_browser_flags(self):
        self._start(port=9100, browser=False)
        cmd = self.calls[0]
        self.assertEqual(cmd[6:8], ["--port", "9100"])
        self.assertNotIn("--open", cmd)

    def test_key_flag_reaches_the_config(self):
        self._start(**{"api_key": "plugh" + "2"})
        cfg = json.loads((self.conf / "router.json").read_text())
        self.assertEqual(cfg["api_key"], "plugh" + "2")

    def test_attaches_when_an_icarus_server_owns_the_port(self):
        with mock.patch.object(setup, "server_on_port", return_value=("xestrata", ["alpha"])), \
             mock.patch.object(setup, "systemd_service_active", return_value=False), \
             mock.patch("webbrowser.open", return_value=True), \
             redirect_stdout(io.StringIO()):
            rc = setup.start_router(self.have, None)
        self.assertEqual(rc, 0)
        self.assertEqual(self.calls, [])              # not started twice

    def test_a_foreign_server_on_the_port_is_left_to_the_server(self):
        with mock.patch.object(setup, "server_on_port", return_value=("other", [])), \
             redirect_stdout(io.StringIO()):
            setup.start_router(self.have, None)
        self.assertEqual(len(self.calls), 1)          # server.py gets the busy port, as before


class CleanInstallCase(ConfCase):
    """A clean install (no model config yet) with no flags: the router shell comes up - the CLI's four questions
    belong to --setup/--model, and the web UI's first-run wizard (auto-opened against the live server) installs
    the first model.  Nothing outside the tmp dir is touched: the data folder, the earlier-config adoption and
    the checkout/web-search/script-guard setup are stubbed, and PACKAGED is truthy so no pip install runs."""

    def setUp(self):
        super().setUp()
        self.calls = []
        data = self.conf / "data"          # inside this test's own tmp dir: unique, cleaned up with it
        data.mkdir()
        for name in ("data_folder", "previous_config", "move_checkout_configs", "web_search_setup",
                     "script_guard_setup", "load_settings"):
            self.assertTrue(hasattr(setup, name), name)
        patches = [
            mock.patch("subprocess.call", side_effect=lambda cmd, **kw: self.calls.append(list(cmd)) or 0),
            mock.patch.object(setup, "server_on_port", return_value=None),
            mock.patch.object(setup, "systemd_service_active", return_value=False),
            mock.patch.object(setup, "data_folder", return_value=(data, [])),
            mock.patch.object(setup, "previous_config", return_value=None),
            mock.patch.object(setup, "load_settings", return_value={}),
            mock.patch.object(setup, "move_checkout_configs"),
            mock.patch.object(setup, "web_search_setup"),
            mock.patch.object(setup, "script_guard_setup"),
            mock.patch.object(setup, "PACKAGED", {"version": "test"}),
            mock.patch("webbrowser.open", return_value=True),
            mock.patch.object(sys, "argv", ["setup.py", "--host", "0.0.0.0"]),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_no_flags_on_a_clean_install_starts_the_shell(self):
        with redirect_stdout(io.StringIO()) as out:
            rc = setup.main()
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.calls), 1)
        cmd = self.calls[0]
        self.assertEqual(cmd[:2], [sys.executable, str(ROOT / "serve" / "server.py")])
        self.assertEqual(cmd[2:4], ["--engine", "xestrata"])
        self.assertIn(str(self.conf / "router.json"), cmd)
        cfg = json.loads((self.conf / "router.json").read_text())
        self.assertEqual((cfg["router"], cfg["host"], cfg["port"]), (True, "0.0.0.0", 8095))
        text = out.getvalue()
        self.assertIn("Starting router mode", text)
        self.assertNotIn("checking your PC", text)     # the CLI install flow never ran

    def test_cli_install_flag_runs_the_install_flow_not_the_shell(self):
        # --cli-install is the CLI install flow under the name a first launch asks for: it sets a.setup, so the
        # gate is skipped and the flow is entered (its first act, step 1, stubbed to raise) - no shell starts.
        class Entered(Exception):
            pass
        with mock.patch.object(sys, "argv", ["setup.py", "--cli-install"]), \
             mock.patch.object(setup, "start_router", side_effect=AssertionError("shell must not start")), \
             mock.patch.object(setup, "step", side_effect=Entered), \
             redirect_stdout(io.StringIO()):
            with self.assertRaises(Entered):
                setup.main()
        self.assertEqual(self.calls, [])              # no server.py was ever started

    def test_explicit_install_flags_do_not_start_the_shell(self):
        # --setup on a clean install is the install flow, not the shell: the gate is skipped.  The flow's first
        # act (step 1, "checking your PC") is stubbed to raise, so nothing heavy runs - the point is that the
        # install flow was entered and start_router was NOT, and no server.py was started.
        class Entered(Exception):
            pass
        with mock.patch.object(sys, "argv", ["setup.py", "--setup"]), \
             mock.patch.object(setup, "start_router", side_effect=AssertionError("shell must not start")), \
             mock.patch.object(setup, "step", side_effect=Entered), \
             redirect_stdout(io.StringIO()):
            with self.assertRaises(Entered):
                setup.main()
        self.assertEqual(self.calls, [])              # no server.py was ever started


if __name__ == "__main__":
    unittest.main(verbosity=2)
