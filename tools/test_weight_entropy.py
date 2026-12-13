# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/weight_entropy.py: the formats' fields against ggml's loops written out, the estimates on known distributions,
the real coder, and a small GGUF from end to end."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weight_entropy as we  # noqa: E402


def q5_reference(block: bytes) -> list[int]:
    """dequantize_row_q5_K's codes."""
    qh, ql, out = block[16:48], block[48:176], []
    u1, u2 = 1, 2
    for j in range(4):
        part = ql[32 * j:32 * j + 32]
        out += [(part[i] & 15) + (16 if qh[i] & u1 else 0) for i in range(32)]
        out += [(part[i] >> 4) + (16 if qh[i] & u2 else 0) for i in range(32)]
        u1, u2 = u1 << 2, u2 << 2
    return out


def q6_reference(block: bytes) -> list[int]:
    """dequantize_row_q6_K's codes."""
    out = []
    for n in range(2):
        ql, qh = block[64 * n:64 * n + 64], block[128 + 32 * n:160 + 32 * n]
        out += [(ql[i] & 15) | ((qh[i] & 3) << 4) for i in range(32)]
        out += [(ql[i + 32] & 15) | (((qh[i] >> 2) & 3) << 4) for i in range(32)]
        out += [(ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4) for i in range(32)]
        out += [(ql[i + 32] >> 4) | (((qh[i] >> 6) & 3) << 4) for i in range(32)]
    return out


def scale_min(j: int, d: bytes) -> tuple[int, int]:
    """get_scale_min_k4."""
    if j < 4:
        return d[j] & 63, d[j + 4] & 63
    return (d[j + 4] & 15) | ((d[j - 4] >> 6) << 4), (d[j + 4] >> 4) | ((d[j] >> 6) << 4)


class WeightEntropy(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def blocks(self, kind: str, n: int = 5) -> np.ndarray:
        return self.rng.integers(0, 256, (n, we.BLOCK_GEOMETRY[kind][1]), dtype=np.uint8)

    def test_codes(self):
        for kind, reference in (("Q5_K", q5_reference), ("Q6_K", q6_reference)):
            b = self.blocks(kind)
            code, _, scale = we.unpack(kind, b.reshape(-1))
            self.assertEqual(code.tolist(), [v for x in b for v in reference(x.tobytes())], kind)
            self.assertEqual(len(scale), len(code))

    def test_q4_codes_are_the_low_nibbles(self):
        q5 = self.blocks("Q5_K")
        q5[:, 16:48] = 0
        q4 = np.concatenate([q5[:, :16], q5[:, 48:]], axis=1)
        self.assertEqual(we.unpack("Q4_K", q4.reshape(-1))[0].tolist(), we.unpack("Q5_K", q5.reshape(-1))[0].tolist())

    def test_scales(self):
        b = self.blocks("Q5_K")
        _, side, scale = we.unpack("Q5_K", b.reshape(-1))
        want = [scale_min(j, x[4:16].tobytes()) for x in b for j in range(8)]
        self.assertEqual(list(zip(side["scales"].tolist(), side["mins"].tolist())), want)
        self.assertEqual(scale[::32].tolist(), [s for s, _ in want])
        b = self.blocks("Q6_K")
        _, side, scale = we.unpack("Q6_K", b.reshape(-1))
        self.assertEqual(side["scales"].tolist(), b[:, 192:208].reshape(-1).tolist())
        self.assertEqual(side["d"].tolist(), [struct.unpack("<H", x[208:210].tobytes())[0] for x in b])

    def test_estimates(self):
        flat = np.full(32, 1000)
        self.assertAlmostEqual(we.entropy(flat), 5.0)
        self.assertGreaterEqual(we.bitmap_bits(flat, 5)[0], 5.0)       # nothing to win on even codes
        self.assertAlmostEqual(we.dtans_bits(flat, 5, 10 ** 9), 5.0)
        skewed = np.zeros(32, np.int64)
        skewed[:2] = 9600, 400
        self.assertLess(we.entropy(skewed), 0.25)
        self.assertAlmostEqual(we.bitmap_bits(skewed, 5)[0], 1 + 5 * 0.04)
        self.assertGreaterEqual(we.dtans_bits(skewed, 5, 10 ** 9), 4.0)   # no symbol under 4 bits
        f = we.slots(np.array([10 ** 6, 1, 0, 5]))
        self.assertEqual((int(f.sum()), int(f[2])), (we.TABLE, 0))
        self.assertGreaterEqual(int(f[1]), 1)

    def test_context(self):
        a = self.rng.integers(0, 16, 100000)
        free = np.bincount(a[:-1] * 16 + a[1:], minlength=256).reshape(16, 16)
        self.assertLess(we.conditional_gain(free), 0.001)
        self.assertAlmostEqual(we.conditional_gain(np.diag(np.full(16, 100))), 4.0, delta=0.15)

    def test_real_coder(self):
        code = np.clip(np.rint(self.rng.normal(16, 5, 200000)), 0, 31).astype(np.uint8)
        h = we.entropy(np.bincount(code, minlength=32))
        bits = we.rans_measured(code, 32)
        self.assertGreaterEqual(bits, h)
        self.assertLess(bits, h + 0.05)

    def test_break_even(self):
        beside, after = we.break_even(40.0, 1.25)
        self.assertEqual(beside, 40.0)
        self.assertAlmostEqual(after, 200.0)
        self.assertEqual(we.break_even(40.0, 1.0)[1], float("inf"))

    def test_a_file(self):
        """Counts of a tensor split over experts are the tensor's."""
        b = self.blocks("Q6_K", 4 * 2 * 3)                             # rows of 4 blocks, 2 rows, 3 experts
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.bin"
            p.write_bytes(b"\0" * 96 + b.tobytes())
            size = len(b.tobytes())
            part = [we.scan((str(p), 96, size // 3, "Q6_K", 1024, i, i + 1, int(i == 0))) for i in range(3)]
            info = {"name": "t", "type": "Q6_K", "row": 1024, "experts": 3, "bytes": size}
            r = we.summarize(info, part)
        self.assertEqual(r["weights"], 24 * 256)
        self.assertAlmostEqual(r["code_bits"]["entropy, a table a tensor"],
                               we.entropy(np.bincount(we.unpack("Q6_K", b.reshape(-1))[0], minlength=64)))
        self.assertGreater(we.total([r])["ratio"]["bound with context"], 0.9)


if __name__ == "__main__":
    unittest.main()
