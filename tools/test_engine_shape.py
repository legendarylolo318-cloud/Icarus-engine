# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The per-model shaped-engine build (POST /models/build-engine): a model of another shape - a Qwen4-35B-A3B -
whose run config names engine-<geometry>/icarus-engine, which --engine-only never compiles.  Everything runs
against fakes and tmp folders: the registry is mocked where it would scan the disk, wizard_build.start_build is
mocked where it would spawn setup.py, and the run-config folder is a tmp dir - no test touches the live server
(:8095), the real ~/.config/xestrata or a real compiler."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import engine_build, net_pool


class FakeSvc:
    """The pieces of serve.Service the build path touches: config_path (router_swap.config_dir)."""

    def __init__(self, config_path=None):
        self.config_path = config_path


def write_config(folder, name, **cfg):
    (Path(folder) / name).write_text(json.dumps(cfg), encoding="utf-8")


class ModelShapeTests(unittest.TestCase):
    """net_pool.model_shape: a model id -> the one shape its run config names, or why it has none."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_dir = self.root / "config"
        self.cfg_dir.mkdir()
        self.svc = FakeSvc(config_path=str(self.cfg_dir / "run.json"))

    def tearDown(self):
        self._tmp.cleanup()

    def row(self, **over):
        r = {"id": "qwen4-35b", "title": "Qwen4-35B", "family": "gguf",
             "path": str(self.root / "M.gguf"), "_files": [], "_match": "qwen4-35b",
             "status": "unloaded", "configured": True}
        r.update(over)
        return r

    def shape(self, mid, rows=None):
        reg = {"models": [self.row()] if rows is None else rows, "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg):
            return net_pool.model_shape(self.svc, {}, mid)

    def test_unknown_model(self):
        geo, why = self.shape("no-such-model")
        self.assertIsNone(geo)
        self.assertIn("no model", why)

    def test_model_without_a_run_config(self):
        geo, why = self.shape("qwen4-35b")                  # nothing written in the config folder
        self.assertIsNone(geo)
        self.assertIn("no run config", why)

    def test_flash_next_shape_uses_the_shared_engine(self):
        write_config(self.cfg_dir, "xestrata-qwen4.json", model_name="qwen4-35b",
                     custom={"geometry": "flash_next"})
        geo, why = self.shape("qwen4-35b")
        self.assertIsNone(geo)
        self.assertIn("shared engine", why)

    def test_no_geometry_uses_the_shared_engine(self):
        write_config(self.cfg_dir, "xestrata-qwen4.json", model_name="qwen4-35b", custom={})
        geo, why = self.shape("qwen4-35b")
        self.assertIsNone(geo)
        self.assertIn("shared engine", why)

    def test_a_shaped_model_names_its_geometry(self):
        write_config(self.cfg_dir, "xestrata-qwen4.json", model_name="qwen4-35b",
                     custom={"geometry": "qwen4_35b_a3b"})
        geo, why = self.shape("qwen4-35b")
        self.assertEqual(geo, "qwen4_35b_a3b")
        self.assertIsNone(why)


class MarkConfiguredShapeTests(unittest.TestCase):
    """net_pool._mark_configured now also exposes each configured row's geometry and whether the engine its
    config names (cfg["exe"]) is on this PC - what the Models tab's Build engine button keys off."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_dir = self.root / "config"
        self.cfg_dir.mkdir()
        self.svc = FakeSvc(config_path=str(self.cfg_dir / "run.json"))
        self.exe = self.root / "engine-qwen4_35b_a3b" / "icarus-engine"

    def tearDown(self):
        self._tmp.cleanup()

    def row(self, **over):
        r = {"id": "qwen4-35b", "title": "Qwen4-35B", "family": "gguf",
             "path": str(self.root / "M.gguf"), "_files": [], "_match": "qwen4-35b",
             "status": "unloaded"}
        r.update(over)
        return r

    def test_a_configured_row_with_its_engine_built(self):
        self.exe.parent.mkdir(parents=True)
        self.exe.write_bytes(b"")
        write_config(self.cfg_dir, "xestrata-qwen4.json", model_name="qwen4-35b",
                     exe=str(self.exe), custom={"geometry": "qwen4_35b_a3b"})
        rows = [self.row()]
        net_pool._mark_configured(self.svc, rows)
        self.assertIs(rows[0]["configured"], True)
        self.assertEqual(rows[0]["geometry"], "qwen4_35b_a3b")
        self.assertIs(rows[0]["engine_built"], True)

    def test_a_configured_row_whose_engine_is_missing(self):
        write_config(self.cfg_dir, "xestrata-qwen4.json", model_name="qwen4-35b",
                     exe=str(self.exe), custom={"geometry": "qwen4_35b_a3b"})   # exe never created
        rows = [self.row()]
        net_pool._mark_configured(self.svc, rows)
        self.assertIs(rows[0]["configured"], True)
        self.assertEqual(rows[0]["geometry"], "qwen4_35b_a3b")
        self.assertIs(rows[0]["engine_built"], False)

    def test_an_unconfigured_row_has_no_shape_flags(self):
        rows = [self.row()]                                       # no config written
        net_pool._mark_configured(self.svc, rows)
        self.assertIs(rows[0]["configured"], False)
        self.assertIsNone(rows[0]["geometry"])
        self.assertIsNone(rows[0]["engine_built"])


class EngineShapeBuildTests(unittest.TestCase):
    """serve/engine_build.py's shape build: the command POST /models/build-engine runs, and its job start."""

    def test_shape_argv_is_the_engine_shape_compile(self):
        argv = engine_build.shape_argv("qwen4_35b_a3b")
        self.assertEqual(argv[0], engine_build.sys.executable)
        self.assertEqual(argv[1], str(engine_build.ROOT / "setup.py"))
        self.assertEqual(argv[2:], ["--engine-shape", "qwen4_35b_a3b", "--yes"])

    def test_start_shape_needs_a_geometry(self):
        for body in ({}, {"geometry": ""}, {"geometry": "   "}, None, "not a dict"):
            code, resp = engine_build.start_shape(body)
            self.assertEqual(code, 400)
            self.assertIn("geometry", resp["error"]["message"])

    def test_start_shape_delegates_to_wizard_build(self):
        with mock.patch.object(engine_build.wizard_build, "start_build",
                               return_value=(200, {"ok": True, "job": "j1"})) as sb:
            code, resp = engine_build.start_shape({"geometry": "qwen4_35b_a3b", "id": "m1"})
        self.assertEqual(code, 200)
        self.assertEqual(resp["job"], "j1")
        body, hooks = sb.call_args[0]
        self.assertEqual(body["geometry"], "qwen4_35b_a3b")
        self.assertEqual(hooks["command"][2:], ["--engine-shape", "qwen4_35b_a3b", "--yes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
