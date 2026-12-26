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

from serve import engine_build, model_adopt, net_pool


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
        self.assertEqual(calls[0][0][-2:], ["--vision", "yes"])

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


    # -- existing-config detection, adopt and overwrite (serve/model_adopt.py) ------

    def stale_row(self):
        """A row whose files live under <root>/llamaModels/NemoChonk - the shape a moved drive has on
        the new side - with its mmproj beside them and a trained length of 196608."""
        sub = self.root / "llamaModels" / "NemoChonk"
        sub.mkdir(parents=True, exist_ok=True)
        model = sub / "M-00001-of-00003.gguf"
        model.write_bytes(b"\0" * 2048)
        mm = sub / "mmproj-BF16.gguf"
        mm.write_bytes(b"\0" * 64)
        return (self.row(id="nano", title="NemoChonk-Nano", family="nemochonk", path=str(model),
                         _files=[str(model)], mmproj=str(mm), context=196608), model, mm)

    def stale_config(self, old_root="/old/drive", name="xestrata-custom-m.json"):
        """The run config a moved drive leaves behind: every recorded path under the old root, the
        name setup.py gives this model's files (its first shard's stem, slugged: custom-m)."""
        old = f"{old_root}/llamaModels/NemoChonk/M-00001-of-00003.gguf"
        cfg = {
            "exe": f"{old_root}/Icarus-engine/engine/icarus-engine",
            "tokenizer": f"{old_root}/XeStrata-data/tokenizers/custom-m/tokenizer",
            "model_name": "nemochonk-custom-m",
            "args": ["--native", old, "--max-context", "196608"],
            "custom_args": f"--mtp {old_root}/llamaModels/NemoChonk/mtp.gguf --layer-split auto",
            "lib_dirs": [f"{old_root}/Icarus-engine/.tools/lib"],
            "model_gb": 53.4,
            "custom": {"name": "custom-m", "arch": "nemochonk",
                       "files": [{"path": old, "size": 123, "mtime": 1}], "plain": True},
            "vision": {"mmproj": f"{old_root}/llamaModels/NemoChonk/mmproj-BF16.gguf",
                       "model": old, "exe": f"{old_root}/Icarus-engine/engine/icarus-vision"},
        }
        p = self.cfg_dir / name
        p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        return p, cfg

    def test_model_tag_slugs_the_first_shard(self):
        row = {"path": "/mnt/x/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"}
        self.assertEqual(model_adopt.model_tag(row),
                         "custom-nemochonk-nano-95b-a7b-preview-ud-q4-k-xl")
        self.assertEqual(model_adopt.model_tag({"path": ""}), "")

    def test_find_existing_is_none_when_already_configured(self):
        row, model, _ = self.stale_row()
        # a config whose --native matches the row's current files: configured, not colliding
        (self.cfg_dir / "xestrata-nano.json").write_text(
            json.dumps({"args": ["--native", str(model)]}), encoding="utf-8")
        self.assertIsNone(model_adopt.find_existing(row, self.cfg_dir))

    def test_setup_plan_reports_the_colliding_config(self):
        row, _, _ = self.stale_row()
        cfg_path, _ = self.stale_config()
        reg = {"models": [row], "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg), \
             mock.patch.object(model_adopt, "engine_state", return_value={
                 "built": False, "geometry": None, "engine_dir": str(model_adopt.ROOT / "engine"),
                 "version": None}):
            code, resp = net_pool.setup_plan(self.svc, {}, "nano")
        self.assertEqual(code, 200)
        self.assertEqual(resp["existing"]["path"], str(cfg_path))
        self.assertEqual(resp["existing"]["files_missing"], 1)
        self.assertEqual(resp["existing"]["context"], 196608)
        self.assertEqual(resp["contexts"], [8192, 32768, 65536, 131072, 196608])
        self.assertFalse(resp["engine"]["built"])
        # an unknown id is a 404, and a model with no colliding config gets existing: null
        with mock.patch.object(net_pool, "registry", return_value=reg):
            self.assertEqual(net_pool.setup_plan(self.svc, {}, "nope")[0], 404)
        (self.cfg_dir / "xestrata-custom-m.json").unlink()
        with mock.patch.object(net_pool, "registry", return_value=reg):
            code, resp = net_pool.setup_plan(self.svc, {}, "nano")
        self.assertEqual(code, 200)
        self.assertIsNone(resp["existing"])

    def test_adopt_repairs_the_config_in_place(self):
        row, model, mm = self.stale_row()
        cfg_path, _ = self.stale_config()
        # the tokenizer's new-drive self, so the repair can bring it back
        tok = self.root / "XeStrata-data" / "tokenizers" / "custom-m" / "tokenizer"
        tok.parent.mkdir(parents=True)
        tok.write_text("x", encoding="utf-8")
        reg = {"models": [row], "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg), \
             mock.patch.object(model_adopt, "engine_state", return_value={
                 "built": False, "geometry": None, "engine_dir": str(model_adopt.ROOT / "engine"),
                 "version": None}), \
             mock.patch.object(engine_build, "start", return_value=(200, {"job": "fakebuild"})), \
             mock.patch.object(engine_build, "start_shape", return_value=(200, {"job": "fakebuild"})):
            code, resp = net_pool.model_setup(self.svc, {}, {"id": "nano", "mode": "adopt"})
        self.assertEqual(code, 200)
        self.assertEqual(resp["status"], "adopted")
        self.assertEqual(resp["build_job"], "fakebuild")      # the engine is not built: a build job starts
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["args"][saved["args"].index("--native") + 1], str(model))
        self.assertEqual(saved["custom"]["files"][0]["path"], str(model))
        self.assertEqual(saved["tokenizer"], str(tok))        # brought back via the drive remap
        self.assertIn(str(self.root) + "/llamaModels/NemoChonk/mtp.gguf", saved["custom_args"])
        self.assertEqual(saved["vision"]["mmproj"], str(mm))  # the row's mmproj, it exists
        self.assertEqual(saved["vision"]["model"], str(model))
        self.assertEqual(saved["exe"], str(model_adopt.ROOT / "engine" / "icarus-engine"))
        self.assertEqual(saved["vision"]["exe"], str(model_adopt.ROOT / "engine" / "icarus-vision"))
        self.assertNotIn("/old/drive/Icarus-engine/.tools/lib", saved["lib_dirs"])
        # what could not be brought back is reported, and the old file is kept beside the new one
        self.assertIn(str(self.root) + "/llamaModels/NemoChonk/mtp.gguf", resp["missing"])
        self.assertTrue(resp["repaired"])
        backup = cfg_path.with_name(cfg_path.name + ".pre-adopt")
        self.assertTrue(backup.exists())
        self.assertIn("/old/drive", backup.read_text(encoding="utf-8"))

    def test_adopt_without_a_config_409s(self):
        row, _, _ = self.stale_row()
        reg = {"models": [row], "active": None, "dirs": []}
        with mock.patch.object(net_pool, "registry", return_value=reg):
            code, resp = net_pool.model_setup(self.svc, {}, {"id": "nano", "mode": "adopt"})
        self.assertEqual(code, 409)
        self.assertIn("never set up", resp["error"]["message"])

    def test_collision_without_a_mode_409s_and_runs_nothing(self):
        row, _, _ = self.stale_row()
        cfg_path, _ = self.stale_config()
        code, resp, calls = self.call({"id": "nano"}, rows=[row])
        self.assertEqual(code, 409)
        self.assertEqual(resp["existing"], str(cfg_path))
        self.assertIn("adopt", resp["error"]["message"])
        self.assertIn("overwrite", resp["error"]["message"])
        self.assertEqual(calls, [])

    def test_unknown_mode_400s(self):
        row, _, _ = self.stale_row()
        self.stale_config()
        code, resp, calls = self.call({"id": "nano", "mode": "frobnicate"}, rows=[row])
        self.assertEqual(code, 400)
        self.assertIn("mode", resp["error"]["message"])
        self.assertEqual(calls, [])

    def test_overwrite_moves_the_config_aside_and_runs_setup(self):
        row, model, _ = self.stale_row()
        cfg_path, _ = self.stale_config()
        code, resp, calls = self.call({"id": "nano", "mode": "overwrite", "context": 196608},
                                      rows=[row])
        self.assertEqual(code, 200)
        self.assertTrue(Path(resp["moved_aside"]).exists())
        self.assertFalse(cfg_path.exists())                    # the old name is free for setup.py
        argv, _ = calls[0]
        self.assertEqual(argv[argv.index("--gguf") + 1], str(model))
        self.assertEqual(argv[argv.index("--context") + 1], "196608")

    def test_context_choice_reaches_argv(self):
        code, _, calls = self.call({"id": "ornith-1.5-122b", "context": 131072})
        self.assertEqual(code, 200)
        argv, _ = calls[0]
        self.assertEqual(argv[argv.index("--context") + 1], "131072")


if __name__ == "__main__":
    unittest.main(verbosity=2)
