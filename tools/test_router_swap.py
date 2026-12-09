# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/router_swap.py: the in-place model swap. Everything runs against fakes and tmp folders - no
test re-execs, drains, closes or loads a real engine, no test touches the live server (:8095) or the
real ~/.config/xestrata, and the registry is mocked where it would otherwise scan the disk."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import router_swap


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeEngine:
    def __init__(self, close_fails=False):
        self.close_fails = close_fails
        self.closes = 0

    def close(self):
        self.closes += 1
        if self.close_fails:
            raise RuntimeError("Icarus is still releasing GPU/RAM")


class FakeSvc:
    """The pieces of serve.Service the swap touches: begin_drain, unload, engine, draining, config_path."""

    def __init__(self, busy_times=0, unload_result="unloaded", engine=None, config_path=None):
        self.engine = engine if engine is not None else FakeEngine()
        self.busy_times = busy_times
        self.unload_result = unload_result
        self.unload_calls = 0
        self.draining = False
        self.begin_drains = 0
        self.config_path = config_path
        self.pre_execv_cleanup = None

    def begin_drain(self):
        self.draining = True
        self.begin_drains += 1

    def unload(self):
        self.unload_calls += 1
        if self.begin_drains == 0:
            raise AssertionError("unload() before begin_drain()")
        return "busy" if self.unload_calls <= self.busy_times else self.unload_result


def make_hooks(clock=None, execv=None, exit_=None, logs=None):
    """Hooks with a fake clock, a synchronous spawn and recording execv/exit - the swap never gets real."""
    clock = clock or FakeClock()
    calls = {"execv": [], "exit": [], "spawn": 0}
    logs = logs if logs is not None else []

    def _spawn(fn):
        calls["spawn"] += 1
        fn()

    def _execv(py, argv):
        calls["execv"].append((py, list(argv)))

    def _exit(code):
        calls["exit"].append(code)

    hooks = {"sleep": clock.sleep, "now": clock.now, "spawn": _spawn, "execv": execv or _execv,
             "exit": exit_ or _exit, "log": logs.append, "python": "/fake/python"}
    return hooks, calls, clock, logs


class FolderCase(unittest.TestCase):
    """A tmp folder with one valid target config: engine exe, tokenizer/vocab.json, two GGUF shards."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "config"
        self.folder.mkdir()
        self.exe = self.root / "engine" / "icarus-engine"
        self.exe.parent.mkdir()
        self.exe.write_text("#!/bin/sh\n")
        self.tok = self.root / "pack" / "tokenizer"
        self.tok.mkdir(parents=True)
        (self.tok / "vocab.json").write_text("{}")
        self.gguf1 = self.root / "models" / "Model-X-UD-Q4_K_XL-00001-of-00002.gguf"
        self.gguf1.parent.mkdir()
        self.gguf1.write_text("x")
        self.gguf2 = self.root / "models" / "Model-X-UD-Q4_K_XL-00002-of-00002.gguf"
        self.gguf2.write_text("x")
        self.cfg_path = self.folder / "xestrata-model-x.json"
        self.write_cfg(self.cfg_path, native=str(self.gguf1))

    def write_cfg(self, path, native=None, pack=None, exe=True, tokenizer=True, model_name="model-x"):
        args = []
        if native:
            args += ["--native", native]
        if pack:
            args += ["--pack", pack]
        cfg = {"exe": str(self.exe) if exe else "", "args": args,
               "tokenizer": str(self.tok) if tokenizer else "", "model_name": model_name}
        Path(path).write_text(json.dumps(cfg), encoding="utf-8")
        return cfg

    def gguf_row(self, **over):
        row = {"id": "model-x", "title": "Model X", "family": "qwen", "quant": "UD-Q4_K_XL",
               "path": str(self.gguf1), "_files": [str(self.gguf1), str(self.gguf2)],
               "_match": "Model-X-UD-Q4_K_XL-00001-of-00002", "status": "unloaded"}
        row.update(over)
        return row

    def pack_row(self, packdir, **over):
        row = {"id": "zed-pack", "title": "Zed", "family": "pack", "path": str(packdir),
               "_files": [], "_match": Path(packdir).name, "status": "unloaded"}
        row.update(over)
        return row

    def marker(self):
        return json.loads(router_swap.marker_path(self.folder).read_text(encoding="utf-8"))


class TestDiscovery(FolderCase):
    def test_model_config_files_skips_sidecars(self):
        (self.folder / "xestrata-other.json").write_text("{}")
        (self.folder / "xestrata-other.shared-settings.json").write_text("{}")
        names = [p.name for p in router_swap.model_config_files(self.folder)]
        self.assertEqual(names, ["xestrata-model-x.json", "xestrata-other.json"])

    def test_model_config_files_missing_folder(self):
        self.assertEqual(router_swap.model_config_files(self.root / "nope"), [])

    def test_read_config_rules(self):
        self.assertEqual(router_swap.read_config(self.cfg_path)["model_name"], "model-x")
        bom = self.folder / "xestrata-bom.json"
        bom.write_bytes(json.dumps({"model_name": "b"}).encode("utf-8-sig"))
        self.assertEqual(router_swap.read_config(bom), {"model_name": "b"})
        bad = self.folder / "xestrata-bad.json"
        bad.write_text("{not json")
        self.assertEqual(router_swap.read_config(bad), {})
        self.assertEqual(router_swap.read_config(self.root / "missing.json"), {})

    def test_config_identity(self):
        shards, pack = router_swap.config_identity(router_swap.read_config(self.cfg_path))
        self.assertEqual(shards, {str(self.gguf1), str(self.gguf2)})
        self.assertIsNone(pack)
        p = self.folder / "xestrata-pack.json"
        self.write_cfg(p, pack=str(self.root / "packs" / "Zed-Pack"))
        _, pack2 = router_swap.config_identity(router_swap.read_config(p))
        self.assertEqual(pack2, "Zed-Pack")

    def test_find_config_for_gguf_row_newest_wins(self):
        decoy = self.folder / "xestrata-decoy.json"
        other = self.root / "models" / "Other-00001-of-00001.gguf"
        other.write_text("x")
        self.write_cfg(decoy, native=str(other), model_name="other")
        os.utime(decoy, (2**31, 2**31))                      # a newer config that matches nothing
        self.assertEqual(router_swap.find_config_for(self.gguf_row(), self.folder), self.cfg_path)
        dup = self.folder / "xestrata-model-x-again.json"    # the same model set up twice: newest wins
        self.write_cfg(dup, native=str(self.gguf1), model_name="model-x")
        os.utime(dup, (2**31, 2**31))
        os.utime(self.cfg_path, (1, 1))
        self.assertEqual(router_swap.find_config_for(self.gguf_row(), self.folder), dup)

    def test_find_config_for_pack_row_case_insensitive(self):
        packdir = self.root / "packs" / "Zed-Pack"
        packdir.mkdir(parents=True)
        cfgp = self.folder / "xestrata-zed.json"
        self.write_cfg(cfgp, pack=str(packdir))
        self.assertEqual(router_swap.find_config_for(self.pack_row(packdir), self.folder), cfgp)
        self.assertEqual(router_swap.find_config_for(self.pack_row(packdir, _match="zed-pack"),
                                                     self.folder), cfgp)

    def test_find_config_for_none(self):
        ghost = self.gguf_row(id="ghost", _files=[], _match="ghost", path=str(self.root / "models" / "g.gguf"))
        self.assertIsNone(router_swap.find_config_for(ghost, self.folder))
        self.assertIsNone(router_swap.find_config_for(self.gguf_row(), self.root / "nope"))

    def test_config_dir_from_svc_and_fallback(self):
        self.assertEqual(router_swap.config_dir(FakeSvc(config_path=str(self.cfg_path))), self.folder)

        class NoCfg:
            config_path = None

        self.assertEqual(router_swap.config_dir(NoCfg()), router_swap.places.user_dir("config"))


class TestValidate(FolderCase):
    def test_valid(self):
        cfg, reason = router_swap.validate_target(self.cfg_path)
        self.assertEqual(reason, "")
        self.assertEqual(cfg["model_name"], "model-x")

    def test_missing_file(self):
        cfg, reason = router_swap.validate_target(self.folder / "xestrata-nope.json")
        self.assertEqual(cfg, {})
        self.assertIn("cannot be read", reason)

    def test_no_model_args(self):
        p = self.folder / "xestrata-empty.json"
        self.write_cfg(p, native=None)
        _, reason = router_swap.validate_target(p)
        self.assertIn("names no model", reason)

    def test_missing_exe(self):
        p = self.folder / "xestrata-noexe.json"
        self.write_cfg(p, native=str(self.gguf1), exe=False)
        _, reason = router_swap.validate_target(p)
        self.assertIn("does not exist", reason)

    def test_missing_tokenizer_vocab(self):
        p = self.folder / "xestrata-notok.json"
        cfg = self.write_cfg(p, native=str(self.gguf1))
        cfg["tokenizer"] = str(self.root / "nowhere" / "tokenizer")
        p.write_text(json.dumps(cfg))
        _, reason = router_swap.validate_target(p)
        self.assertIn("vocab.json", reason)

    def test_missing_model_file(self):
        p = self.folder / "xestrata-gone.json"
        self.write_cfg(p, native=str(self.root / "models" / "deleted-00001-of-00001.gguf"))
        _, reason = router_swap.validate_target(p)
        self.assertIn("does not exist", reason)


class TestBuildArgv(unittest.TestCase):
    def test_replaces_config_drops_open_preserves_rest(self):
        argv = ["/x/serve/server.py", "--engine", "xestrata", "--config", "/old.json",
                "--port", "8095", "--open", "--host", "0.0.0.0", "--gpu", "0,2"]
        out = router_swap.build_argv(Path("/new.json"), argv=argv)
        self.assertEqual(out, [str(router_swap.SERVER_PY), "--engine", "xestrata", "--port", "8095",
                               "--host", "0.0.0.0", "--gpu", "0,2", "--config", "/new.json"])

    def test_equals_form_and_bare_start(self):
        out = router_swap.build_argv(Path("/new.json"), argv=["server.py", "--config=/old.json", "--port", "1"])
        self.assertNotIn("--config=/old.json", out)
        self.assertEqual(out[-2:], ["--config", "/new.json"])
        out2 = router_swap.build_argv(Path("/new.json"), argv=["server.py"])
        self.assertEqual(out2, [str(router_swap.SERVER_PY), "--config", "/new.json"])

    def test_trailing_config_without_value(self):
        out = router_swap.build_argv(Path("/new.json"), argv=["server.py", "--config"])
        self.assertEqual(out, [str(router_swap.SERVER_PY), "--config", "/new.json"])


class TestWaitIdle(FolderCase):
    def test_idle_after_busy(self):
        svc = FakeSvc(busy_times=2)
        hooks, calls, clock, logs = make_hooks()
        self.assertTrue(router_swap.wait_idle(svc, hooks, timeout=10))
        self.assertTrue(svc.draining)
        self.assertEqual(svc.begin_drains, 1)
        self.assertEqual(svc.unload_calls, 3)
        self.assertLess(clock.t, 1010.0)

    def test_timeout(self):
        svc = FakeSvc(busy_times=10**6)
        hooks, calls, clock, logs = make_hooks()
        self.assertFalse(router_swap.wait_idle(svc, hooks, timeout=2))
        self.assertGreaterEqual(clock.t, 1002.0)
        self.assertIn("aborted", " ".join(logs))

    def test_unload_exception_counts_as_busy(self):
        class Boom(FakeSvc):
            def unload(self):
                self.unload_calls += 1
                if self.unload_calls < 3:
                    raise RuntimeError("EngineStuck: still releasing")
                return "unloaded"

        svc = Boom()
        hooks, calls, clock, logs = make_hooks()
        self.assertTrue(router_swap.wait_idle(svc, hooks, timeout=30))
        self.assertIn("refused to unload", " ".join(logs))


class TestExecuteSwap(FolderCase):
    def ctx(self):
        return {"mid": "model-x", "title": "Model X", "target": self.cfg_path, "folder": self.folder,
                "argv": router_swap.build_argv(self.cfg_path, argv=["server.py"]), "timeout": 10}

    def test_happy_path(self):
        svc = FakeSvc()
        hooks, calls, clock, logs = make_hooks()
        self.assertTrue(router_swap.execute_swap(svc, self.ctx(), hooks))
        self.assertEqual(len(calls["execv"]), 1)
        py, argv = calls["execv"][0]
        self.assertEqual(py, "/fake/python")
        self.assertEqual(argv[0], "/fake/python")            # os.execv's argv[0]: the interpreter...
        self.assertEqual(argv[1], str(router_swap.SERVER_PY))  # ...then the script, then its args
        self.assertEqual(argv[-2:], ["--config", str(self.cfg_path)])
        self.assertEqual(svc.engine.closes, 1)
        self.assertTrue(svc.draining)                  # the gate stays closed: the process is on its way out
        self.assertEqual(self.marker()["state"], "swapping")
        self.assertEqual(self.marker()["model"], "model-x")
        self.assertEqual(calls["exit"], [])

    def test_drain_timeout_aborts(self):
        svc = FakeSvc(busy_times=10**6)
        hooks, calls, clock, logs = make_hooks()
        self.assertFalse(router_swap.execute_swap(svc, self.ctx(), hooks))
        self.assertEqual(calls["execv"], [])
        self.assertFalse(svc.draining)                 # the drain is undone: the old model keeps serving
        self.assertEqual(svc.engine.closes, 0)
        self.assertEqual(self.marker()["state"], "aborted")

    def test_engine_stuck_aborts(self):
        svc = FakeSvc(engine=FakeEngine(close_fails=True))
        hooks, calls, clock, logs = make_hooks()
        self.assertFalse(router_swap.execute_swap(svc, self.ctx(), hooks))
        self.assertEqual(calls["execv"], [])
        self.assertFalse(svc.draining)
        self.assertEqual(self.marker()["state"], "aborted")
        self.assertIn("releasing", self.marker()["reason"])

    def test_pre_execv_cleanup_runs_and_failures_do_not_stop(self):
        ran = []

        def bad():
            raise ValueError("x")

        svc = FakeSvc()
        svc.pre_execv_cleanup = [lambda: ran.append(1), bad]
        hooks, calls, clock, logs = make_hooks()
        router_swap.execute_swap(svc, self.ctx(), hooks)
        self.assertEqual(ran, [1])
        self.assertEqual(len(calls["execv"]), 1)
        self.assertIn("cleanup step failed", " ".join(logs))

    def test_non_iterable_cleanup_does_not_block(self):
        svc = FakeSvc()
        svc.pre_execv_cleanup = 42                      # list(42) raises TypeError inside execute_swap
        hooks, calls, clock, logs = make_hooks()
        self.assertTrue(router_swap.execute_swap(svc, self.ctx(), hooks))
        self.assertEqual(len(calls["execv"]), 1)
        self.assertEqual(svc.engine.closes, 1)

    def test_execv_failure_exits(self):
        def boom(py, argv):
            raise OSError("ENOEXEC")

        svc = FakeSvc()
        hooks, calls, clock, logs = make_hooks(execv=boom)
        router_swap.execute_swap(svc, self.ctx(), hooks)
        self.assertEqual(calls["exit"], [1])
        self.assertEqual(self.marker()["state"], "failed")
        self.assertIn("CRITICAL", " ".join(logs))


class TestStartSwap(FolderCase):
    def test_404_unknown_id(self):
        svc = FakeSvc()
        hooks, calls, clock, logs = make_hooks()
        code, body = router_swap.start_swap(svc, {}, "ghost", rows=[self.gguf_row()], hooks=hooks)
        self.assertEqual(code, 404)
        self.assertEqual(calls["spawn"], 0)

    def test_501_no_config_names_setup_py(self):
        svc = FakeSvc()
        hooks, calls, clock, logs = make_hooks()
        row = self.gguf_row(id="ghost2", _match="ghost", path=str(self.root / "models" / "ghost.gguf"))
        code, body = router_swap.start_swap(svc, {}, "ghost2", rows=[row], hooks=hooks)
        self.assertEqual(code, 501)
        self.assertIn("setup.py --setup --gguf", body["error"]["message"])
        self.assertEqual(calls["spawn"], 0)

    def test_501_pack_row_names_pack_command(self):
        svc = FakeSvc()
        hooks, calls, clock, logs = make_hooks()
        row = self.pack_row(self.root / "packs" / "Gone", path=str(self.root / "packs" / "Gone"))
        code, body = router_swap.start_swap(svc, {}, row["id"], rows=[row], hooks=hooks)
        self.assertEqual(code, 501)
        self.assertIn("--setup --pack", body["error"]["message"])

    def test_503_invalid_target(self):
        svc = FakeSvc(config_path=str(self.cfg_path))
        hooks, calls, clock, logs = make_hooks()
        p = self.folder / "xestrata-broken.json"
        cfg = self.write_cfg(p, native=str(self.gguf1))
        cfg["tokenizer"] = str(self.root / "nowhere")
        p.write_text(json.dumps(cfg))
        os.utime(p, (2**31, 2**31))                    # newer than the valid config, so it wins the match
        code, body = router_swap.start_swap(svc, {}, "model-x", rows=[self.gguf_row()], hooks=hooks)
        self.assertEqual(code, 503)
        self.assertIn("vocab.json", body["error"]["message"])
        self.assertEqual(calls["spawn"], 0)

    def test_200_swaps_and_releases_the_guard(self):
        svc = FakeSvc(config_path=str(self.cfg_path))
        hooks, calls, clock, logs = make_hooks()
        code, body = router_swap.start_swap(svc, {}, "model-x", rows=[self.gguf_row()], hooks=hooks)
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "swapping")
        self.assertEqual(body["model"], "model-x")
        self.assertEqual(body["config"], str(self.cfg_path))
        self.assertEqual(body["model_name"], "model-x")   # the UI matches /v1/status against this exact string
        self.assertEqual(calls["spawn"], 1)
        self.assertEqual(len(calls["execv"]), 1)       # the synchronous spawn ran the whole swap inline
        self.assertEqual(calls["execv"][0][1][-2:], ["--config", str(self.cfg_path)])
        self.assertFalse(getattr(svc, "_router_swap", False))
        self.assertEqual(self.marker()["state"], "swapping")

    def test_409_while_a_swap_is_running(self):
        svc = FakeSvc()
        svc._router_swap = True
        hooks, calls, clock, logs = make_hooks()
        code, body = router_swap.start_swap(svc, {}, "model-x", rows=[self.gguf_row()], hooks=hooks)
        self.assertEqual(code, 409)
        self.assertEqual(calls["spawn"], 0)

    def test_unexpected_crash_undoes_drain(self):
        # an unexpected failure between drain and execv must not leave the server draining with no model
        class Crashy(FakeSvc):
            @property
            def pre_execv_cleanup(self):
                raise RuntimeError("boom")

            @pre_execv_cleanup.setter
            def pre_execv_cleanup(self, v):
                pass

        svc = Crashy()
        hooks, calls, clock, logs = make_hooks()
        code, body = router_swap.start_swap(svc, {}, "model-x", rows=[self.gguf_row()],
                                            folder=self.folder, hooks=hooks)
        self.assertEqual(code, 200)
        self.assertFalse(svc.draining)
        self.assertEqual(calls["execv"], [])
        self.assertEqual(self.marker()["state"], "aborted")
        self.assertIn("crashed", " ".join(logs))

    def test_rows_none_uses_the_registry(self):
        svc = FakeSvc(config_path=str(self.cfg_path))
        hooks, calls, clock, logs = make_hooks()
        with mock.patch.object(router_swap.net_pool, "registry",
                               return_value={"models": [self.gguf_row()], "active": None,
                                             "dirs": []}) as m:
            code, body = router_swap.start_swap(svc, {}, "model-x", hooks=hooks)
        self.assertEqual(code, 200)
        m.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
