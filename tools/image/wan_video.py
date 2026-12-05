# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/image/wan_video.py - Wan 2.2 A14B's image-to-video from a prompt: the prompts tokenized as Wan's
HuggingfaceTokenizer does it (wan/modules/tokenizers.py with clean='whitespace': HTML entities undone, the
whitespace collapsed, at most 512 ids with </s>), by the SentencePiece model umT5's file carries
(tools/strata_unigram.py), then icarus-image-wan-video run on them.

    python tools/image/wan_video.py --engine build/free/icarus-image-wan-video --models DIR \\
        --image first.png --prompt "..." --out video [--negative "..."] [engine options: --frames 81 ...]

DIR holds the two experts and umT5-XXL by their distributed names (Wan2.2_I2V_High*.safetensors,
Wan2.2_I2V_Low*.safetensors, umt5*.safetensors); --high, --low and --text name them one by one instead.  ftfy's
repair of broken text, which Wan's cleaning starts with, is not done.
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tools/, for strata_unigram
from strata_unigram import UnigramTokenizer  # noqa: E402

# Wan's own negative prompt (wan/configs/shared_config.py's sample_neg_prompt)
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
            "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
            "杂乱的背景，三条腿，背景人很多，倒着走")
LIMIT = 512


def clean(text: str) -> str:
    """Wan's basic_clean (without ftfy) and whitespace_clean."""
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


def prompt_ids(tok: UnigramTokenizer, text: str) -> list[int]:
    eos = int(tok.special_ids.get("tokenizer.ggml.eos_token_id", 1))
    return tok.encode(clean(text))[:LIMIT - 1] + [eos]


def find(models: Path, pattern: str) -> str:
    hits = sorted(models.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"wan_video: {len(hits)} files match {models}/{pattern}: name the one with an option")
    return str(hits[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", required=True, help="icarus-image-wan-video")
    ap.add_argument("--models", type=Path, help="the folder of the experts and umT5-XXL")
    ap.add_argument("--high")
    ap.add_argument("--low")
    ap.add_argument("--text")
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default=NEGATIVE, help="the negative prompt (Wan's own by default; '' for none)")
    ap.add_argument("--out", required=True, help="the video's path without its extension")
    a, rest = ap.parse_known_args()
    if a.models is not None:
        a.high = a.high or find(a.models, "Wan2.2_I2V_High*.safetensors")
        a.low = a.low or find(a.models, "Wan2.2_I2V_Low*.safetensors")
        a.text = a.text or find(a.models, "umt5*.safetensors")
    if not (a.high and a.low and a.text):
        ap.error("give --models or all of --high, --low and --text")
    tok = UnigramTokenizer.from_safetensors(a.text)
    with tempfile.TemporaryDirectory() as tmp:
        ids = Path(tmp) / "ids.txt"
        ids.write_text(" ".join(map(str, prompt_ids(tok, a.prompt))))
        cmd = [a.engine, "--high", a.high, "--low", a.low, "--text", a.text, "--image", a.image, "--ids", str(ids),
               "--out", a.out]
        if a.negative:
            neg = Path(tmp) / "neg.txt"
            neg.write_text(" ".join(map(str, prompt_ids(tok, a.negative))))
            cmd += ["--neg-ids", str(neg)]
        return subprocess.call(cmd + rest)


if __name__ == "__main__":
    sys.exit(main())
