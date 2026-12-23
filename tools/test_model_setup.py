# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/net_pool.py's setup jobs (POST /models/setup). Everything runs against fakes and tmp folders:
the registry is mocked where it would scan the disk, setup.py is never run for real (a fake Popen emits
canned --json event lines), and the pool's state file is redirected into a tmp folder - no test touches
the live server (:8095) or the real ~/.config/xestrata."""
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import net_pool


class FakeSvc:
    """The pieces of serve.Service the setup path touches: config_path (router_swap.config_dir)."""

    def __init__(self, config_path=None):
        self.config_path = config_path


class FakeProc:
    """A setup.py process: yields canned stdout lines, then exits with `code`."""

    def __init__(self, lines, code=0):
        self.stdout = iter(lines)
        self.code = code
        self.kills = 0

    def kill(self):
        self.kills += 1

    def wait(self):
        return self.code


class BlockingProc:
    """A setup.py that never finishes: its stdout blocks until kill() releases it (the timeout test)."""

    def __init__(self):
        self.released = threading.Event()
        self.kills = 0
        self.stdout = self._lines()

    def _lines(self):
        self.released.wait(timeout=10)
        return
        yield                                     # pragma: no cover - keeps this a generator

    def kill(self):
        self.kills += 1
        self.released.set()

    def wait(self):
        self.released.wait(timeout=10)
        return -9


def ev(kind, text=""):
    return json.dumps({"type": kind, "text": text})


class SetupTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_dir = self.root / "config"
        self.cfg_dir.mkdir()
        self.svc = FakeSvc(config_path=str(self.cfg_dir / "run.json"))
        self.gguf = self.root / "models" / "M-00001-of-00003.gguf"
        self.gguf.parent.mkdir()
        self.gguf.write_bytes(b"")               # the endpoint only checks that the path exists
        self.state = self.root / "net_pool.json"
        net_pool._JOBS.clear()
        self._patches = [mock.patch.object(net_pool, "state_path", return_value=self.state)]
        for p in self._patches:
            p.start()

    def tearDown(self):
        net_pool._JOBS.clear()
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    # -- helpers ------------------------------------------------------------------

    def row(self, **over):
        r = {"id": "ornith-1.5-122b", "title": "Ornith-1.5-122B", "family": "qwen36moe",
             "path": str(self.gguf), "_files": [str(self.gguf)], "_match": "ornith-1.5-122b",
             "status": "unloaded", "configured": False}
        r.update(over)
        return r

    def call(self, body, proc=None, rows=None, hooks_over=None):
        """model_setup with a synchronous spawn and a recording popen; -> (code, resp, calls)."""
        calls = []

        def popen(argv, cwd):
            calls.append((list(argv), cwd))
            return proc if proc is not None else FakeProc([], 0)

        hooks = {"python": "PYMARK", "cwd": str(self.root), "spawn": lambda fn: fn(), "popen": popen}
        hooks.update(hooks_over or {})
        reg = {"models": [self.row()] if rows is None else rows, "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg):
            return net_pool.model_setup(self.svc, {}, body, hooks=hooks) + (calls,)

    def job(self, resp):
        return net_pool.job_view(resp["job"])

    def write_config(self, name="xestrata-ornith.json", **cfg):
        (self.cfg_dir / name).write_text(json.dumps(cfg or {"model_name": "Ornith-1.5-122B"}),
                                         encoding="utf-8")

    # -- the endpoint's guards ----------------------------------------------------

    def test_requires_an_id(self):
        code, resp, calls = self.call({})
        self.assertEqual(code, 400)
        self.assertIn("id", resp["error"]["message"])
        self.assertEqual(calls, [])

    def test_unknown_model(self):
        code, resp, calls = self.call({"id": "nope"}, rows=[])
        self.assertEqual(code, 404)
        self.assertIn("nope", resp["error"]["message"])
        self.assertEqual(calls, [])

    def test_already_configured_runs_nothing(self):
        self.write_config()
        code, resp, calls = self.call({"id": "ornith-1.5-122b"})
        self.assertEqual(code, 200)
        self.assertEqual(resp["status"], "configured")
        self.assertEqual(calls, [])
        self.assertFalse(self.state.exists())          # no job was even created

    def test_missing_files(self):
        code, resp, calls = self.call({"id": "ornith-1.5-122b"},
                                      rows=[self.row(path=str(self.root / "gone.gguf"))])
        self.assertEqual(code, 409)
        self.assertIn("install it again", resp["error"]["message"])
        self.assertEqual(calls, [])

    def test_one_setup_at_a_time(self):
        net_pool._JOBS["busy1"] = {"id": "busy1", "state": "setting", "source": "Other model"}
        code, resp, calls = self.call({"id": "ornith-1.5-122b"})
        self.assertEqual(code, 409)
        self.assertIn("already running", resp["error"]["message"])
        self.assertEqual(calls, [])

    # -- the job itself -----------------------------------------------------------

    def test_gguf_command_and_done(self):
        proc = FakeProc([ev("step", "checking the headers"), ev("ok", "run config written")], code=0)
        with mock.patch.object(net_pool, "_invalidate_registry_cache") as inv:
            code, resp, calls = self.call({"id": "ornith-1.5-122b"}, proc=proc)
        self.assertEqual(code, 200)
        self.assertTrue(resp["ok"])
        argv, cwd = calls[0]
        self.assertEqual(argv, ["PYMARK", str(net_pool.ROOT / "setup.py"), "--setup", "--gguf",
                                str(self.gguf), "--yes", "--no-start", "--json"])
        self.assertEqual(cwd, str(self.root))
        j = self.job(resp)
        self.assertEqual(j["state"], "done")
        self.assertEqual(j["message"], "run config written")
        inv.assert_called_once()
        # the record and the log tail survived in the (tmp) state file
        rec = json.loads(self.state.read_text(encoding="utf-8"))["jobs"][resp["job"]]
        self.assertEqual(rec["state"], "done")
        self.assertTrue(rec["log"][-1].endswith('written"}'))

    def test_pack_row_passes_its_folder_to_gguf(self):
        # setup.py has no --pack flag: a pack IS a folder and --gguf takes folders, so every row
        # goes through --gguf (first shard file for a split GGUF, the folder for a pack)
        pack = self.root / "packs" / "OrnithPack"
        pack.mkdir(parents=True)
        code, resp, calls = self.call({"id": "ornith-1.5-122b"},
                                      rows=[self.row(family="pack", path=str(pack))])
        self.assertEqual(code, 200)
        argv, _ = calls[0]
        self.assertIn("--gguf", argv)
        self.assertIn(str(pack), argv)
        self.assertNotIn("--pack", argv)

    def test_fail_event_becomes_the_error(self):
        proc = FakeProc([ev("step", "reading headers"),
                         ev("fail", "the engine cannot run this architecture")], code=1)
        code, resp, _ = self.call({"id": "ornith-1.5-122b"}, proc=proc)
        self.assertEqual(code, 200)
        j = self.job(resp)
        self.assertEqual(j["state"], "error")
        self.assertIn("cannot run this architecture", j["error"])

    def test_non_json_lines_never_break_the_job(self):
        proc = FakeProc(["downloading shard 2 of 3", "not json at all",
                         ev("ok", "done"), ev("warn", "checksum slow")], code=0)
        code, resp, _ = self.call({"id": "ornith-1.5-122b"}, proc=proc)
        j = self.job(resp)
        self.assertEqual(j["state"], "done")
        self.assertEqual(j["message"], "checksum slow")   # the last event line, chatter ignored

    def test_progress_events_become_messages(self):
        prog = json.dumps({"type": "progress", "what": "reading headers", "done": 2, "total": 3})
        proc = FakeProc([ev("step", "checking"), prog, ev("ok", "written")], code=0)
        code, resp, _ = self.call({"id": "ornith-1.5-122b"}, proc=proc)
        j = self.job(resp)
        self.assertEqual(j["state"], "done")
        self.assertEqual(j["message"], "written")
        # the progress line itself sits in the job's log tail, as emitted
        rec = json.loads(self.state.read_text(encoding="utf-8"))["jobs"][resp["job"]]
        self.assertIn(prog, rec["log"])

    def test_timeout_kills_and_reports(self):
        proc = BlockingProc()
        hooks_over = {"timer": lambda secs, fn: threading.Timer(0.05, fn), "timeout": 30}
        code, resp, _ = self.call({"id": "ornith-1.5-122b"}, proc=proc, hooks_over=hooks_over)
        self.assertEqual(code, 200)
        j = self.job(resp)
        self.assertEqual(j["state"], "error")
        self.assertIn("did not finish", j["error"])
        self.assertEqual(proc.kills, 1)

    def test_a_talking_setup_is_not_cut(self):
        # the guard counts silence: every line setup.py says starts it again (a first engine compile is long)
        armed = []

        class Timer:
            def __init__(self, secs, fn):
                self.cancelled = False
                armed.append(self)

            def start(self):
                pass

            def cancel(self):
                self.cancelled = True
        lines = [ev("step", "compiling"), ev("progress", "x"), ev("ok", "written")]
        code, resp, _ = self.call({"id": "ornith-1.5-122b"}, proc=FakeProc(lines, 0),
                                  hooks_over={"timer": Timer, "timeout": 30})
        self.assertEqual(self.job(resp)["state"], "done")
        self.assertEqual(len(armed), 1 + len(lines))          # armed at start, then again after every line
        self.assertTrue(all(t.cancelled for t in armed))      # and none left running

    def test_build_steps_show_with_their_share(self):
        log = lambda t: json.dumps({"type": "log", "text": t})          # noqa: E731
        lines = [log("-- Configuring done"), log("[12/63] Building CXX object x.o"), log("warning: noise")]
        code, resp, _ = self.call({"id": "ornith-1.5-122b"}, proc=FakeProc(lines, 1))
        j = self.job(resp)
        self.assertEqual(j["progress"], 19.0)
        self.assertIn("[12/63]", j["error"])                  # the last thing it said, since nothing failed louder

    def test_unstartable_popen_reports(self):
        def boom(argv, cwd):
            raise OSError("no such interpreter")
        hooks_over = {"popen": boom}
        code, resp, _ = self.call({"id": "ornith-1.5-122b"}, hooks_over=hooks_over)
        j = self.job(resp)
        self.assertEqual(j["state"], "error")
        self.assertIn("cannot start setup.py", j["error"])

    # -- the wizard's model step (POST /wizard/model-dir) ---------------------------

    def model_dir(self, body, rows=None):
        reg = {"models": [self.row()] if rows is None else rows, "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg):
            return net_pool.wizard_model_dir(self.svc, {}, body)

    def test_model_dir_registers_the_folder_and_lists_its_models(self):
        code, resp = self.model_dir({"path": str(self.gguf.parent)})
        self.assertEqual(code, 200)
        self.assertEqual([m["id"] for m in resp["models"]], ["ornith-1.5-122b"])
        self.assertIs(resp["models"][0]["configured"], False)
        st = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertIn(str(self.gguf.parent.resolve()), st["dirs"])
        # a .gguf path means its folder; the folder is kept once
        code, resp = self.model_dir({"path": str(self.gguf)})
        self.assertEqual(code, 200)
        st = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertEqual(st["dirs"].count(str(self.gguf.parent.resolve())), 1)

    def test_model_dir_leaves_out_other_folders_and_incomplete_models(self):
        other = self.row(id="elsewhere", path="/somewhere/else.gguf")
        half = self.row(id="half", _incomplete=True)
        code, resp = self.model_dir({"path": str(self.gguf.parent)}, rows=[self.row(), other, half])
        self.assertEqual([m["id"] for m in resp["models"]], ["ornith-1.5-122b"])

    def test_model_dir_refuses_a_missing_folder(self):
        code, resp = self.model_dir({"path": str(self.root / "nope")})
        self.assertEqual(code, 400)
        self.assertIn("no such folder", resp["error"]["message"])
        self.assertFalse(self.state.exists())
        self.assertEqual(self.model_dir({})[0], 400)

    def test_model_dir_hf_names_the_download_folder(self):
        with mock.patch.object(net_pool, "_settings", return_value={"data_dir": str(self.root / "data")}):
            code, resp = self.model_dir({"hf": "owner/repo-GGUF"})
        self.assertEqual(code, 200)
        self.assertEqual(resp["path"], str(self.root / "data" / "models" / "hf--owner--repo-GGUF"))
        self.assertEqual(self.model_dir({"hf": "not a repo"})[0], 400)

    # -- the registry's configured flag -------------------------------------------

    def test_mark_configured(self):
        rows = [self.row()]
        net_pool._mark_configured(self.svc, rows)
        self.assertIs(rows[0]["configured"], False)
        self.write_config()
        rows = [self.row()]
        net_pool._mark_configured(self.svc, rows)
        self.assertIs(rows[0]["configured"], True)

    def test_mark_configured_never_raises(self):
        class Broken:                                # config_dir blows up: the flag is simply left off
            config_path = None
        with mock.patch("serve.router_swap.config_dir", side_effect=RuntimeError("boom")):
            rows = [self.row()]
            rows[0].pop("configured")           # a row the lookup never got to touch
            net_pool._mark_configured(Broken(), rows)
        self.assertNotIn("configured", rows[0])

    # -- vision mmproj auto-detection and POST /models/vision ---------------------

    @staticmethod
    def _write_gguf(path: Path, kvs: list) -> None:
        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, 0, len(kvs))
        for k, v in kvs:
            kb = k.encode("utf-8")
            buf += struct.pack("<Q", len(kb)) + kb
            if isinstance(v, str):
                vb = v.encode("utf-8")
                buf += struct.pack("<IQ", 8, len(vb)) + vb
            else:
                buf += struct.pack("<II", 4, int(v))
        path.write_bytes(bytes(buf))

    def test_find_mmproj_same_and_parent_dir_width_match(self):
        sub = self.root / "NemoChonk" / "UD-Q4_K_XL"
        sub.mkdir(parents=True)
        model = sub / "NemoChonk-Nano.gguf"
        self._write_gguf(model, [("general.architecture", "nemochonk"), ("nemochonk.embedding_length", 3072)])
        wrong = sub.parent / "mmproj-wrong.gguf"
        self._write_gguf(wrong, [("general.architecture", "clip"), ("clip.vision.projection_dim", 2048)])
        self.assertIsNone(net_pool.find_mmproj(model, arch="nemochonk", embd=3072))
        right = sub.parent / "mmproj-BF16.gguf"
        self._write_gguf(right, [("general.architecture", "clip"), ("clip.vision.projection_dim", 3072),
                                 ("clip.projector_type", "pixtral")])
        self.assertEqual(net_pool.find_mmproj(model, arch="nemochonk", embd=3072), str(right))
        # non-vision architecture returns None even when a matching width mmproj sits beside it
        self.assertIsNone(net_pool.find_mmproj(model, arch="glm5next", embd=3072))

    def test_setup_vision_flag(self):
        code, _, calls = self.call({"id": "ornith-1.5-122b", "vision": False})
        self.assertEqual(code, 200)
        self.assertEqual(calls[0][0][-2:], ["--vision", "no"])
        net_pool._JOBS.clear()
        code, _, calls = self.call({"id": "ornith-1.5-122b", "vision": True})
        self.assertEqual(code, 200)
        self.assertEqual(calls[0][0][-2:], ["--vision", "auto"])

    def test_model_vision_toggle_enable_and_disable(self):
        mm = self.gguf.parent / "mmproj-BF16.gguf"
        self._write_gguf(mm, [("general.architecture", "clip"), ("clip.vision.projection_dim", 3072)])
        cfg_file = self.cfg_dir / "xestrata-nano.json"
        cfg_file.write_text(json.dumps({
            "exe": str(self.root / "engine" / "icarus-engine"),
            "args": ["--native", str(self.gguf), "--max-context", "131072"],
            "model_name": "NemoChonk-Nano",
            "custom_args": "--vision --ram-reserve-mib 8192",
        }), encoding="utf-8")
        row = self.row(id="nemochonk-nano", title="NemoChonk-Nano", family="nemochonk",
                       mmproj=str(mm), mmproj_name=mm.name, configured=True)
        reg = {"models": [row], "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg):
            code, resp = net_pool.model_vision(self.svc, {}, {"id": "nemochonk-nano", "enabled": True})
        self.assertEqual(code, 200)
        self.assertIs(resp["vision_enabled"], True)
        self.assertEqual(resp["mmproj_name"], "mmproj-BF16.gguf")
        saved = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["vision"]["mmproj"], str(mm.resolve()))
        self.assertIn("--vision", saved["args"])
        self.assertTrue(cfg_file.with_name(cfg_file.name + ".bak").exists())

        with mock.patch.object(net_pool, "registry", return_value=reg):
            code, resp = net_pool.model_vision(self.svc, {}, {"id": "nemochonk-nano", "enabled": False})
        self.assertEqual(code, 200)
        self.assertIs(resp["vision_enabled"], False)
        saved = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.assertNotIn("vision", saved)
        self.assertNotIn("--vision", saved["args"])
        self.assertEqual(saved["custom_args"], "--ram-reserve-mib 8192")


if __name__ == "__main__":
    unittest.main(verbosity=2)
