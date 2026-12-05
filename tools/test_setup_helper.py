# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for a helper PC in setup (--helper, --net-helper, --pair-helper; serve/net_helper.py).  No service is made and no
engine is run.

    python -m unittest tools.test_setup_helper
"""
from __future__ import annotations

import json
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
        t = net_helper.unit_text(Path('/opt/x y/100%/$a"b/icarus-net-worker'), ["/l 1", "/l2"],
                                 net_helper.worker_args(allow="10.0.0.2"))
        self.assertIn('ExecStart="/opt/x y/100%%/$$a\\"b/icarus-net-worker" "--port" "5555" "--gpu-experts" "auto" '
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

    def test_the_image_helper_beside_it(self):
        calls: list = []
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"XDG_CONFIG_HOME": d}), \
                mock.patch.object(net_helper, "systemctl", side_effect=lambda *a: calls.append(a) or done(0)):
            image = (Path("/e/icarus-image"), net_helper.image_args(allow="10.0.0.2"))
            self.assertEqual("", net_helper.turn_on(Path("/x"), ["/l"], [], image))
            t = net_helper.unit_path(net_helper.IMAGE_UNIT).read_text(encoding="utf-8")
            self.assertIn('ExecStart="/e/icarus-image" "--net-image-serve" "--port" "5557" "--allow" "10.0.0.2"\n', t)
            self.assertIn("Description=Icarus image helper\n", t)
            self.assertIn('Environment="LD_LIBRARY_PATH=/l"\n', t)
            self.assertEqual([("daemon-reload",), ("enable", net_helper.UNIT), ("restart", net_helper.UNIT),
                              ("enable", net_helper.IMAGE_UNIT), ("restart", net_helper.IMAGE_UNIT)], calls)
            calls.clear()   # a PC without the image engine now: its service is taken out
            self.assertEqual("", net_helper.turn_on(Path("/x"), [], []))
            self.assertFalse(net_helper.unit_path(net_helper.IMAGE_UNIT).exists())
            self.assertIn(("disable", "--now", net_helper.IMAGE_UNIT), calls)
            self.assertEqual("", net_helper.turn_on(Path("/x"), [], [], image))
            calls.clear()
            self.assertEqual("", net_helper.turn_off())
            self.assertEqual(("disable", "--now", net_helper.IMAGE_UNIT), calls[0])
            self.assertFalse(net_helper.unit_path(net_helper.IMAGE_UNIT).exists())
            self.assertFalse(net_helper.unit_path().exists())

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


class WindowsService(unittest.TestCase):
    """The helper on Windows: a login entry (HKCU Run) that starts a runner, which keeps the worker going."""

    def test_on_and_off(self):
        runs: list = []
        started: list = []
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"LOCALAPPDATA": d}), \
                mock.patch.object(net_helper, "win_set_run", side_effect=runs.append), \
                mock.patch.object(net_helper, "win_runner_pid", return_value=0), \
                mock.patch.object(net_helper.subprocess, "Popen", side_effect=lambda c, **kw: started.append(c)):
            self.assertEqual("", net_helper.win_turn_on(Path("C:/i/icarus-net-worker.exe"), ["C:/i/lib"], ["-p"]))
            cfg = json.loads((net_helper.win_dir() / "helper.json").read_text(encoding="utf-8"))
            self.assertEqual({"exe": str(Path("C:/i/icarus-net-worker.exe")), "lib_dirs": ["C:/i/lib"],
                              "args": ["-p"]}, cfg)
            self.assertEqual([None, subprocess.list2cmdline(net_helper.win_runner())], runs)
            self.assertEqual([net_helper.win_runner()], started)
            self.assertEqual("--run-helper", started[0][-1])
            self.assertEqual("", net_helper.win_turn_off())
            self.assertEqual(None, runs[-1])

    def test_the_runner_starts_a_failed_worker_again(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"LOCALAPPDATA": d}), \
                mock.patch.object(net_helper.time, "sleep") as sleep:
            mark = Path(d) / "ran"
            code = (f"import pathlib, sys; p = pathlib.Path({str(mark)!r}); n = p.exists(); p.touch(); "
                    "print('worker', 'again' if n else 'first'); sys.exit(0 if n else 3)")
            net_helper.win_dir().mkdir(parents=True)
            (net_helper.win_dir() / "helper.json").write_text(json.dumps(
                {"exe": sys.executable, "lib_dirs": [d], "args": ["-c", code]}), encoding="utf-8")
            self.assertEqual(0, net_helper.run_helper())
            sleep.assert_called_once_with(5)
            self.assertFalse((net_helper.win_dir() / "helper.pid").exists())
            with mock.patch.object(net_helper, "WIN", True):
                self.assertEqual("worker first\nworker again", net_helper.log())

    def test_the_runner_keeps_the_image_helper_beside_the_worker(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"LOCALAPPDATA": d}), \
                mock.patch.object(net_helper, "win_set_run"), mock.patch.object(net_helper, "win_runner_pid", return_value=0), \
                mock.patch.object(net_helper.subprocess, "Popen"):
            self.assertEqual("", net_helper.win_turn_on(Path("C:/i/w.exe"), [], ["-p"],
                                                        (Path("C:/i/icarus-image.exe"), net_helper.image_args())))
            cfg = json.loads((net_helper.win_dir() / "helper.json").read_text(encoding="utf-8"))
            self.assertEqual({"exe": str(Path("C:/i/icarus-image.exe")), "args": ["--net-image-serve", "--port", "5557"]},
                             cfg["image"])
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"LOCALAPPDATA": d}):
            net_helper.win_dir().mkdir(parents=True)
            # the runner: the image helper on its own thread, its own log; the worker's exit ends the runner
            mark = Path(d) / "image-ran"
            img = f"import pathlib; pathlib.Path({str(mark)!r}).touch(); print('image helper')"
            cfg = {"exe": sys.executable, "args": ["-c", "import time; time.sleep(1.5)"],
                   "image": {"exe": sys.executable, "args": ["-c", img]}}
            (net_helper.win_dir() / "helper.json").write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(0, net_helper.run_helper())
            self.assertTrue(mark.exists())
            self.assertIn("image helper", (net_helper.win_dir() / "image-helper.log").read_text(encoding="utf-8"))

    def test_the_firewall_rule_is_only_said(self):
        with mock.patch.object(net_helper, "WIN", True), mock.patch.object(net_helper.subprocess, "run") as run:
            cmds = net_helper.firewall_note()
        run.assert_not_called()
        self.assertTrue(any("netsh advfirewall firewall add rule" in c and "localport=5555" in c for c in cmds))


class HelperEngine(unittest.TestCase):
    """--helper on compiles the engine where the source has none yet (a PC that is only a helper)."""

    def run_it(self, worker: bool, found: list, packaged=None):
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d)
            if worker:
                (eng / setup.WORKER_EXE).write_bytes(b"")
            a = types.SimpleNamespace(gpu=None, gpus=None, license=None)
            gpu = {"index": 0, "name": "Card", "vram_gb": 16.0, "pci": "0000:03:00.0", "vendor": "amd",
                   "render": "/dev/null"}
            with mock.patch.object(setup, "PACKAGED", packaged), \
                    mock.patch.object(setup, "packaged_engine_dir", return_value=eng), \
                    mock.patch.object(setup, "gpus", return_value=found), \
                    mock.patch.object(setup, "choose_gpus", return_value=[0]), \
                    mock.patch.object(setup, "gpu_info", return_value=gpu), \
                    mock.patch.object(setup.os, "access", return_value=True), \
                    mock.patch.object(setup, "check_build_packages") as packages, \
                    mock.patch.object(setup, "prepare_engine") as prepare, \
                    mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"), mock.patch.object(setup, "step"):
                setup.helper_engine(a)
            return prepare, packages

    def test_compiled_where_there_is_none(self):
        prepare, packages = self.run_it(False, [{"index": 0}])
        prepare.assert_called_once()
        self.assertEqual("Card", prepare.call_args.args[1]["name"])
        packages.assert_called_once_with({"amd"}, mock.ANY)

    def test_on_the_processor_without_a_gpu(self):
        prepare, packages = self.run_it(False, [])
        self.assertTrue(prepare.call_args.args[1]["cpu"])
        packages.assert_not_called()

    def test_kept_where_it_is_built_or_packaged(self):
        with mock.patch.object(setup, "update_installed_engine") as update:
            self.run_it(True, [{"index": 0}])[0].assert_not_called()
        update.assert_called_once()                    # compiled again only where its source changed
        self.run_it(False, [{"index": 0}], packaged={"engine": "engine"})[0].assert_not_called()


class HelperUpdate(unittest.TestCase):
    def test_update_sh_on_a_pc_that_is_only_a_helper(self):
        with tempfile.TemporaryDirectory() as d:
            unit = Path(d) / net_helper.UNIT
            for there in (True, False):
                if there:
                    unit.write_text("")
                else:
                    unit.unlink()
                with mock.patch.object(setup, "PACKAGED", None), \
                        mock.patch.object(net_helper, "unit_path", return_value=unit), \
                        mock.patch.object(setup, "pip_install"), \
                        mock.patch.object(setup, "update_installed_engine") as update, \
                        mock.patch.object(net_helper, "systemctl", return_value=done(0)) as ctl, \
                        mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"):
                    self.assertEqual(0, setup.update_install([]))
                self.assertEqual(there, update.called)
                self.assertEqual(there, ctl.called)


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


class OwnFiles(unittest.TestCase):
    def test_a_model_of_the_users_own_files_has_no_repository(self):
        fam = {"plain": True, "models": {"mine": {"size": 1}}, "mmproj": {"path": "x"}}
        with mock.patch.dict(setup.FAMILIES, {"own-test": fam}):
            self.assertEqual([], setup.family_repos("own-test"))
            self.assertIsNone(setup.family_license("own-test"))


class Plan(unittest.TestCase):
    """Auto mode: a paired helper PC's memory counts in what fits (find_helper, HELPER_GB)."""
    INFO = {"ram_free": 14 << 30, "vram_free": 8 << 30, "threads": 10, "streams": True, "rtt_ms": 0.17, "mb_s": 115}

    def setUp(self):
        self.addCleanup(setattr, setup, "HELPER_GB", 0.0)
        d = Path(tempfile.mkdtemp())
        (d / setup.EXE).touch()
        for p in (mock.patch.object(setup, "say"), mock.patch.object(setup, "save_settings"),
                  mock.patch.object(setup, "packaged_engine_dir", return_value=d)):
            p.start()
            self.addCleanup(p.stop)

    def find(self, answers: dict, net_helper=None, known=()):
        a = types.SimpleNamespace(net_helper=net_helper, net_helper_insecure=False, yes=True)
        with mock.patch.object(setup, "load_settings", return_value={"net_helpers": list(known)}), \
                mock.patch.object(setup.net_helper, "ask_machine", side_effect=lambda e, v, x: answers.get(x, ("away", {}))):
            setup.find_helper(a)
        return a

    def test_the_paired_one_that_answers_is_taken(self):
        a = self.find({"b": ("ok", self.INFO)}, known=["a", "b"])
        self.assertEqual("b", a.net_helper)
        self.assertAlmostEqual((12 * 2**30 + 0.9 * 8 * 2**30) / 1e9, setup.HELPER_GB, places=3)

    def test_none_where_none_answers_or_no_is_said(self):
        self.assertIsNone(self.find({}, known=["a"]).net_helper)
        self.assertEqual(0.0, setup.HELPER_GB)
        self.assertEqual("no", self.find({"b": ("ok", self.INFO)}, "no", ["b"]).net_helper)
        self.assertEqual(0.0, setup.HELPER_GB)

    def test_old_and_unpaired_ones_are_left_out(self):
        for state in ("old", "unpaired"):
            self.find({"a": (state, {})}, known=["a"])
            self.assertEqual(0.0, setup.HELPER_GB, state)

    def test_what_fits(self):
        size = next(m for m, d in setup.MODELS.items() if d.get("budget") and 55 < d["arena_gb"] < 80
                    and "unsloth" in d["families"])
        room = setup.Room(30.0, 16.0, 11.0, 16.0)
        self.assertFalse(setup.size_fits("unsloth", size, room))
        setup.HELPER_GB = 60.0
        self.assertTrue(setup.size_fits("unsloth", size, room))
        self.assertTrue(setup.low_ram_resident(size, 30.0, 16.0))

    def test_a_link_too_slow_to_help_is_left_out_unless_named(self):
        slow = {**self.INFO, "rtt_ms": 9.0}
        self.assertIsNone(self.find({"a": ("ok", slow)}, known=["a"]).net_helper)
        self.assertEqual("b", self.find({"a": ("ok", slow), "b": ("ok", self.INFO)}, known=["a", "b"]).net_helper)
        self.assertEqual("a", self.find({"a": ("ok", slow)}, net_helper="a").net_helper)

    def test_find_takes_the_paired_one_and_its_faster_address(self):
        answers = {"new": ("unpaired", {}), "wifi": ("ok", {**self.INFO, "mb_s": 30}), "wire": ("ok", self.INFO)}
        with mock.patch.object(setup.net_helper, "look_for_helpers", return_value=["adb", *answers]):
            a = self.find(answers, net_helper="find")
            self.assertEqual("wire", a.net_helper)
            self.assertFalse(a.net_helper_auto)
        with mock.patch.object(setup.net_helper, "look_for_helpers", return_value=["adb"]):
            self.assertIsNone(self.find({}, net_helper="find").net_helper)

    def test_a_first_setup_without_the_engine_says_the_helper_is_not_counted(self):
        # a setup from the source builds the engine after the sizes are chosen: they are this PC's alone then
        empty = Path(tempfile.mkdtemp())
        for kw in ({"known": ["pc"]}, {"net_helper": "pc"}):
            with self.subTest(**kw), mock.patch.object(setup, "packaged_engine_dir", return_value=empty), \
                    mock.patch.object(setup, "warn") as warn:
                self.find({"pc": ("ok", self.INFO)}, **kw)
                self.assertEqual(0.0, setup.HELPER_GB)
                self.assertIn("once more", warn.call_args.args[0])
        with mock.patch.object(setup, "packaged_engine_dir", return_value=empty), \
                mock.patch.object(setup, "warn") as warn:
            self.find({})                                      # no helper paired or named: nothing to say
            warn.assert_not_called()

    def test_dropped_where_it_cannot_help(self):
        plain = next(f for f, d in setup.FAMILIES.items() if d.get("plain") and not d.get("dense"))
        size = next(iter(setup.FAMILIES[plain]["models"]))

        def drop(room, auto=True, cards=1):
            setup.HELPER_GB = 20.0
            a = types.SimpleNamespace(net_helper="pc", net_helper_auto=auto)
            setup.drop_helper(a, plain, size, room, cards)
            return a.net_helper, setup.HELPER_GB
        big, small = setup.Room(4096.0, 4096.0, 4096.0, 4096.0), setup.Room(1.0)
        self.assertEqual((None, 0.0), drop(big))                          # fits this PC: faster alone
        self.assertEqual(("pc", 20.0), drop(big, auto=False))             # the user named it
        self.assertEqual(("pc", 20.0), drop(small))
        self.assertEqual((None, 0.0), drop(small, cards=2))
        self.assertEqual((None, 0.0), drop(small._replace(on_cpu=True), auto=False))

    def test_every_setup_writes_the_helper_into_the_settings(self):
        # the Flash-Next setup once planned with the helper's memory and left --net-experts out
        text = Path(setup.__file__).read_text(encoding="utf-8")
        self.assertEqual(text.count("    args += ram_reserve_args(a)\n"),
                         text.count("    args += ram_reserve_args(a)\n    args += net_helper_args(a, eng, lib_dirs)\n"))


class Reserve(unittest.TestCase):
    def test_a_card_with_a_screen_keeps_room_for_the_desktop(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "ok"), \
                mock.patch.object(setup, "gpu_drives_display", return_value=False):
            out = Path(d, "0000:04:00.0", "drm", "card2", "card2-HDMI-A-1")
            out.mkdir(parents=True)
            (out / "enabled").write_text("enabled\n")
            (out / "status").write_text("connected\n")
            g = {"pci": "0000:04:00.0"}
            self.assertTrue(setup.screen_on(g, d))
            self.assertFalse(setup.screen_on({"pci": "0000:05:00.0"}, d))
            for screen, gb, want in ((True, 16, ["--vram-reserve-mib", "2236"]), (True, 8, []), (False, 16, [])):
                args: list = []
                with mock.patch.object(setup, "screen_on", return_value=screen), \
                        mock.patch.object(setup, "gpu_expert_vram", return_value=gb):
                    setup.auto_reserve(args, g)
                self.assertEqual(want, args)


if __name__ == "__main__":
    unittest.main()


class GpuHelpers(unittest.TestCase):
    """This PC's other GPUs are found and used without being named (set_gpu_helpers)."""
    AMD = {"index": 0, "name": "RX 7800 XT", "vram_gb": 16.0, "pci": "0000:03:00.0", "vendor": "amd"}
    NV = {"index": 1, "name": "RTX 3060 Ti", "vram_gb": 8.0, "pci": "0000:04:00.0", "vendor": "nvidia"}
    APU = {"index": 2, "name": "graphics", "vram_gb": 8.0, "pci": "0000:05:00.0", "integrated": True}

    def cards(self, cfg=None, experts=60.0, found=None, problem=None, **a):
        cfg = {"args": [], **(cfg or {})}
        with mock.patch.object(setup, "gpus", return_value=found or [self.AMD, self.NV, self.APU]), \
                mock.patch.object(setup, "gpu_info", return_value=self.AMD), mock.patch.object(setup, "ok"), \
                mock.patch.object(setup, "gpu_problem", side_effect=lambda g: problem if g is self.NV else None):
            setup.set_gpu_helpers(types.SimpleNamespace(**{"gpu": 0, "no_gpu_helpers": False, "moe_gb": experts, **a}),
                                  cfg)
        return cfg

    def test_the_other_card_is_used(self):
        cfg = self.cards()
        self.assertEqual([self.NV["pci"]], cfg["gpu_helpers"])   # of another maker too; never the CPU's graphics
        self.assertEqual(self.AMD["pci"], cfg["gpu_pci"])

    def test_where_it_is_not(self):
        self.assertEqual([], self.cards(experts=0.0)["gpu_helpers"])     # a dense model
        self.assertEqual([], self.cards(experts=8.0)["gpu_helpers"])     # the first card holds every expert
        self.assertEqual([], self.cards(problem="no NVIDIA code")["gpu_helpers"])
        self.assertEqual([], self.cards({"split_pci": ["x"]})["gpu_helpers"])
        self.assertEqual([], self.cards({"images": {"exe": "x"}})["gpu_helpers"])
        self.assertEqual([], self.cards({"args": ["--device", "cpu"]})["gpu_helpers"])
        self.assertEqual([], self.cards(no_gpu_helpers=True)["gpu_helpers"])

    def test_every_setup_asks(self):
        text = Path(setup.__file__).read_text(encoding="utf-8")
        body = text[text.index("def finish_setup("):]
        self.assertIn("    set_gpu_helpers(a, cfg)\n", body[:body.index("\ndef ")])


class MainPc(unittest.TestCase):
    """Which PC should be the main one (net_helper.better_main, setup.main_pc_tip)."""
    @staticmethod
    def pc(ram, vram, ram_gbps, gpu_gbps):
        return {"ram_free": int(ram * 1e9), "vram_free": int(vram * 1e9), "ram_gbps": ram_gbps, "gpu_gbps": gpu_gbps}

    def test_the_faster_memory_wins(self):
        slow, fast = self.pc(61, 16, 36, 500), self.pc(29, 15.5, 85, 550)
        self.assertGreater(net_helper.better_main(slow, fast, 60.4, 1.0), 1.5)
        self.assertLess(net_helper.better_main(fast, slow, 60.4, 1.0), 1.0)
        desktop, laptop = self.pc(28, 16, 89, 550), self.pc(13.5, 7.6, 55, 200)
        # as measured: the desktop runs the model
        self.assertLess(net_helper.better_main(desktop, laptop, 60.4, 1.0), 1.0)

    def test_not_known_says_nothing(self):
        old = {"ram_free": 1, "vram_free": 1}                                      # a worker that did not measure
        self.assertEqual(1.0, net_helper.better_main(self.pc(28, 16, 89, 550), old, 60.0, 1.0))
        self.assertEqual(1.0, net_helper.better_main({}, self.pc(28, 16, 89, 550), 60.0, 1.0))

    def test_long_prompts_favour_the_pc_with_more_ram(self):
        ai, gaming = self.pc(60, 24, 40, 400), self.pc(29, 16, 80, 419)   # 64 GB DDR4 + two GPUs; 32 GB DDR5
        self.assertGreater(net_helper.better_main_prompts(gaming, ai, 109), 1.5)
        self.assertLess(net_helper.better_main_prompts(ai, gaming, 109), 1.0)
        self.assertEqual(1.0, net_helper.better_main_prompts({}, ai, 109))

    def tip(self, here, there, experts):
        a = types.SimpleNamespace(net_helper="pc", net_helper_info=there)
        cfg = {"exe": "/e", "experts_gb": experts, "args": ["--x"]}
        with mock.patch.object(setup.net_helper, "this_machine", return_value=here), \
                mock.patch.object(setup, "ok") as o, mock.patch.object(setup, "warn") as w:
            setup.main_pc_tip(a, cfg)
        self.assertEqual(["--x"], cfg["args"])
        return [c.args[0] for c in w.call_args_list], [c.args[0] for c in o.call_args_list][1:]

    def test_setup_says_it_and_changes_nothing(self):
        slow, fast = self.pc(40, 16, 36, 500), self.pc(40, 15.5, 85, 550)   # the same RAM: replies decide
        warned, said = self.tip(slow, fast, 60.4)
        self.assertEqual(1, len(warned))
        self.assertIn("long prompts", warned[0])
        self.assertEqual(([], []), self.tip(fast, slow, 60.4))

    def test_replies_and_prompts_disagree_both_are_said(self):
        ai, gaming = self.pc(60, 24, 40, 400), self.pc(29, 16, 80, 419)
        warned, said = self.tip(ai, gaming, 60)          # Q4: the gaming PC answers faster, reads prompts slower
        self.assertEqual([], warned)
        self.assertEqual(1, len(said))
        self.assertIn("more slowly", said[0])
        warned, said = self.tip(gaming, ai, 109)          # Q6 on the gaming PC: the AI desktop reads prompts faster
        self.assertEqual(1, len(warned))
        self.assertIn("long prompts", warned[0])
        self.assertEqual(([], []), self.tip(ai, gaming, 109))
