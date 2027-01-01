# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""#3370: the encoder's work folder is made again when a temp cleaner removed it while the encoder was unloaded.

    python -m serve.test_vision_workdir
"""
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import serve.server as server


class WorkDir(unittest.TestCase):
    def test_start_makes_a_removed_work_folder_again(self):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("READY\n"), kill=lambda: None,
                               wait=lambda timeout=None: 0, poll=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            v = server.Vision.__new__(server.Vision)
            v.spawn = (["icarus-vision"], None, None)
            v.dir = Path(tmp) / "icarus-vision-gone"
            v.cache = {"k": (v.dir / "k.sve", 4)}
            seen = []

            def fake_popen(*a, **k):
                seen.append(Path(k["cwd"]).is_dir())      # the real popen raises WinError 267 when it is not
                return proc

            with mock.patch.object(server, "popen", fake_popen):
                v._start()
            self.assertEqual(seen, [True])
            self.assertTrue(v.dir.is_dir())
            self.assertEqual(v.cache, {})                 # its cached embeddings went with the folder

    def test_an_existing_folder_and_its_cache_are_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = server.Vision.__new__(server.Vision)
            v.dir = Path(tmp)
            v.cache = {"k": (v.dir / "k.sve", 4)}
            v._ensure_dir()
            self.assertEqual(len(v.cache), 1)

    def test_a_running_reader_whose_folder_is_gone_starts_again(self):
        """Its cwd is the removed folder: it would not see the picture (upstream #5755, ae04ca2db)."""
        png = b"\x89PNG\r\n\x1a\n" + bytes(16)
        starts = []

        def fake_popen(what, args, cwd=None, **k):
            starts.append(cwd)
            return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("READY 8\nOK 4 2 2 1\n"), pid=0,
                                   kill=lambda: None, terminate=lambda: None, wait=lambda timeout=None: 0,
                                   poll=lambda: 0)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(server, "popen", fake_popen), \
                mock.patch.object(server, "end_gpu_process", lambda proc: None):
            v = server.Vision({"exe": "icarus-vision", "mmproj": "m", "model": "t"}, lazy=True)
            shutil.rmtree(v.dir)
            v.dir = Path(tmp) / "work"
            v.restart()
            self.assertEqual(v.encode(png)[1], 4)
            self.assertTrue(v.all_cached([png]))
            shutil.rmtree(v.dir)
            self.assertFalse(v.all_cached([png]))         # a check starts nothing and leaves the folder missing
            self.assertFalse(v.dir.exists())
            self.assertEqual(len(starts), 1)
            self.assertEqual(v.encode(png)[1], 4)
            self.assertEqual(len(starts), 2)

    def test_the_missing_file_of_a_reader_is_named(self):
        """Upstream 125654bf9: said at the start, not for every picture."""
        with tempfile.TemporaryDirectory() as tmp:
            exe, cpu, proj = (Path(tmp) / n for n in ("gpu", "cpu", "mmproj"))
            cfg = {"exe": str(exe), "mmproj": str(proj), "fallback": {"exe": str(cpu)}}
            proj.touch()
            self.assertEqual(server.vision_missing_file(cfg), str(exe))
            cpu.touch()
            self.assertIsNone(server.vision_missing_file(cfg))      # the processor's reader takes over
            proj.unlink()
            exe.touch()
            self.assertEqual(server.vision_missing_file(cfg), str(proj))


if __name__ == "__main__":
    unittest.main()
