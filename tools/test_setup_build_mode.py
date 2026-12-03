# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The build mode's oneMKL: an option of the default contrib mode, never a stop for a PC whose Intel GPU is the
processor's own graphics, nor at a later run (the settings keep the mode); still a stop where the person asks for the
contrib mode.

    python -m unittest tools.test_setup_build_mode
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


def compiler(license: str = "free") -> dict:
    return {"kind": "intel-llvm", "cxx": "/x/bin/clang++", "env": {}, "lib_dirs": [], "license": license,
            "cuda_archs": [], "hip_archs": [], "onemkl": False}


class OneMklIsOptional(unittest.TestCase):
    def choose(self, license=None, settings=None, mkl=None):
        a = SimpleNamespace(license=license, intel_llvm="/x", intel_llvm_build=False, allow_no_xmx=False, yes=True)
        with contextlib.ExitStack() as s:
            s.enter_context(mock.patch.object(setup, "load_settings", return_value=dict(settings or {})))
            s.enter_context(mock.patch.object(setup, "cuda_archs", return_value=[]))
            s.enter_context(mock.patch.object(setup, "amd_archs", return_value=[]))
            s.enter_context(mock.patch.object(setup, "intel_gpu_present", return_value=True))
            s.enter_context(mock.patch.object(setup, "mkl_root", return_value=mkl))
            s.enter_context(mock.patch.object(setup, "free_compiler", side_effect=lambda d, lic="free": compiler(lic)))
            s.enter_context(mock.patch.object(setup, "new_enough", return_value=True))
            s.enter_context(mock.patch.object(setup, "save_settings"))
            s.enter_context(mock.patch.object(setup, "compiler_version", return_value="7.2.1"))
            s.enter_context(mock.patch.object(Path, "exists", return_value=True))
            s.enter_context(contextlib.redirect_stdout(io.StringIO()))
            return setup.choose_compiler(a, {"pci": "0000:04:00.0", "vendor": "amd"})

    def test_the_default_mode_builds_without_onemkl(self):
        comp = self.choose()
        self.assertEqual("contrib", comp["license"])
        self.assertFalse(comp["onemkl"])

    def test_the_default_mode_takes_onemkl_where_it_is_installed(self):
        self.assertTrue(self.choose(mkl="/opt/intel/oneapi/mkl/latest")["onemkl"])

    def test_a_later_run_with_the_mode_in_the_settings_builds_too(self):
        self.assertFalse(self.choose(settings={"license": "contrib"})["onemkl"])

    def test_contrib_asked_for_still_stops_without_onemkl(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.choose(license="contrib")

    def test_a_rebuild_after_an_update_drops_onemkl_that_is_missing(self):
        with mock.patch.object(setup, "free_compiler", side_effect=lambda d, lic="free": compiler(lic)), \
                mock.patch.object(setup, "cuda_archs", return_value=[]), \
                mock.patch.object(setup, "amd_archs", return_value=[]), \
                mock.patch.object(setup, "intel_gpu_present", return_value=True), \
                mock.patch.object(setup, "mkl_root", return_value=None), \
                mock.patch.object(setup, "compiler_version", return_value="7.2.1"), \
                mock.patch.object(Path, "exists", return_value=True):
            comp = setup.recorded_compiler({"compiler": {"kind": "intel-llvm", "cxx": "/x/bin/clang++",
                                                         "license": "contrib"}})
        self.assertFalse(comp["onemkl"])


if __name__ == "__main__":
    unittest.main()
