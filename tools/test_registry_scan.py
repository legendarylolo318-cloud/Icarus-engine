"""Registry scan must not present non-models as models.

serve/net_pool._scan walks the scan roots (often the repo root itself when
data_dir is the checkout) and would list llama.cpp's ggml-vocab-* test files
and the experimental-speed-projection control-vector GGUF as loadable models.
All registry endpoints (list, load, setup, plan) go through registry(), so
filtering in _scan hides them everywhere, UI included.

Run from the repo root:  PYTHONPATH=. .venv/bin/python tools/test_registry_scan.py
"""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import net_pool


def _gguf(path, arch, name=None):
    """A minimal GGUF v3 header carrying general.architecture (and general.name if given)."""
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b
    kvs = [("general.architecture", arch)] + ([("general.name", name)] if name else [])
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<QQ", 0, len(kvs)))          # 0 tensors, len(kvs) kv
        for key, val in kvs:
            f.write(s(key) + struct.pack("<I", 8) + s(val))


class _Svc:
    config_path = None

    def loaded(self):
        return False


class WalkGgufTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "real-model.gguf").write_bytes(b"")
        (self.root / "ggml-vocab-qwen2.gguf").write_bytes(b"")
        (self.root / "mmproj-f16.gguf").write_bytes(b"")
        deep = self.root / "third_party" / "main" / "llama.cpp" / "models"
        deep.mkdir(parents=True)
        (deep / "ggml-vocab-gemma-4.gguf").write_bytes(b"")
        (deep / "some-other-test.gguf").write_bytes(b"")
        pack = self.root / "third_party" / "nonfree" / "experimental-speed-projection"
        pack.mkdir(parents=True)
        (pack / "Qwen3.8-Flash-Next-experimental-speed-projection.gguf").write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_real_models_are_walked(self):
        found = {p.name for p in net_pool._walk_gguf(self.root)}
        self.assertEqual(found, {"real-model.gguf"})


class ControlVectorTests(unittest.TestCase):
    def test_control_vector_row_is_dropped_by_scan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _gguf(root / "Qwen3.8-Flash-Next-experimental-speed-projection.gguf", "controlvector")
            _gguf(root / "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf", "qwen4exp")
            rows, _active = net_pool._scan(_Svc(), {}, {}, [root])
        self.assertEqual([r["id"] for r in rows], ["qwen3-8-flash-next"])


def _make_pack(folder, source_name):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.txt").write_text(f"from {source_name}\n", encoding="utf-8")
    (folder / "dense.bin").write_bytes(b"")
    (folder / "source.json").write_text(json.dumps([{"name": source_name}]), encoding="utf-8")


class PackDedupTests(unittest.TestCase):
    def test_pack_with_gguf_twin_is_hidden(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _gguf(root / "My Model-UD-Q4_K_XL.gguf", "llama", name="My Model")
            _make_pack(root / "My Model-pack", "My Model-UD-Q4_K_XL.gguf")
            rows, _active = net_pool._scan(_Svc(), {}, {}, [root])
        self.assertEqual([(r["id"], r["family"]) for r in rows], [("my-model", "llama")])

    def test_pack_without_gguf_twin_is_kept(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_pack(root / "Only Pack-pack", "Only Pack Model-UD-Q4_K_XL.gguf")
            rows, _active = net_pool._scan(_Svc(), {}, {}, [root])
        self.assertEqual([(r["family"], r["title"]) for r in rows], [("pack", "Only Pack Model")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
