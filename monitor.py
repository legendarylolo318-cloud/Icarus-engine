#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The web app's Monitor in the terminal: this PC and each helper (another PC, or this PC's other GPU) with its
processor, RAM, GPU load, VRAM, temperature and power, and what the model is doing, redrawn every two seconds from a
running server's GET /metrics.

    python monitor.py [--port 8095] [--host 127.0.0.1] [--every 2] [--once]

Ctrl+C leaves.  --once prints one reading and exits (also when the output is not a terminal).  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.request

GIB = 1 << 30


def fetch(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def bar(pct, width: int = 20) -> str:
    """A bar of `width` cells for a share in percent (empty when unknown)."""
    if not isinstance(pct, (int, float)):
        return " " * (width + 2)
    n = round(max(0.0, min(100.0, pct)) * width / 100)
    return "[" + "#" * n + "." * (width - n) + "]"


def share(used, total) -> float | None:
    return 100.0 * used / total if isinstance(used, (int, float)) and isinstance(total, (int, float)) and total else None


def num(v, fmt: str, unit: str = "") -> str:
    return (fmt % v) + unit if isinstance(v, (int, float)) else "-"


def gib(used, total) -> str:
    if not isinstance(used, (int, float)) or not isinstance(total, (int, float)):
        return "-"
    return f"{used / GIB:.1f} / {total / GIB:.1f} GiB"


def rows(name: str, m: dict) -> list[str]:
    """One machine's (or card's) lines; `m` holds cpu_pct, ram_used/total, gpu_util, vram_used/total, gpu_temp,
    gpu_power as far as they are known."""
    out = [name]
    if "cpu_pct" in m:
        out.append(f"  CPU   {bar(m['cpu_pct'])} {num(m['cpu_pct'], '%5.1f', '%')}")
    if "ram_total" in m:
        r = share(m.get("ram_used"), m.get("ram_total"))
        out.append(f"  RAM   {bar(r)} {num(r, '%5.1f', '%')}  {gib(m.get('ram_used'), m.get('ram_total'))}")
    if m.get("gpu_name"):
        out.append(f"  GPU   {m['gpu_name']}")
    if "gpu_util" in m:
        out.append(f"  load  {bar(m['gpu_util'])} {num(m['gpu_util'], '%5.1f', '%')}")
    if "vram_total" in m:
        v = share(m.get("vram_used"), m.get("vram_total"))
        out.append(f"  VRAM  {bar(v)} {num(v, '%5.1f', '%')}  {gib(m.get('vram_used'), m.get('vram_total'))}")
    extra = [x for x in (num(m.get("gpu_temp"), "%.0f", " °C") if "gpu_temp" in m else "",
                         num(m.get("gpu_power"), "%.0f", " W") if "gpu_power" in m else "") if x]
    if extra:
        out.append("  " + "   ".join(extra))
    return out


def this_pc(d: dict) -> list[str]:
    hw, st = d.get("hardware") or {}, d.get("hardware_static") or {}
    out = rows(f"This PC  {st.get('cpu_name') or ''}".rstrip(),
               {"cpu_pct": hw.get("cpu"), "ram_used": hw.get("ram_used"), "ram_total": hw.get("ram_total")})
    for g in hw.get("gpus") or []:
        roles = ", ".join(g.get("roles") or [])
        out += rows(f"  GPU {g.get('index', '?')}  {g.get('name') or ''}" + (f"  ({roles})" if roles else ""),
                    {"gpu_util": g.get("util"), "vram_used": g.get("mem_used"), "vram_total": g.get("mem_total"),
                     "gpu_temp": g.get("temp"), "gpu_power": g.get("power")})
    return out


def helper(h: dict) -> list[str]:
    kind = "This PC's other GPU" if h.get("local") else "Helper PC"
    if h.get("role") == "image":   # icarus-image --net-image-serve: part of the image model, not the experts
        kind = "Image helper (this PC)" if h.get("local") else "Image helper PC"
    age = h.get("age_s")
    late = f"  (last reading {age:.0f} s ago)" if isinstance(age, (int, float)) and age > 6 else ""
    return rows(f"{kind}  {h.get('address', '?')}{late}", h)


def rate(tokens, ms) -> float | None:
    return tokens / (ms / 1000) if isinstance(tokens, (int, float)) and isinstance(ms, (int, float)) and ms > 0 else None


def speeds(d: dict) -> list[str]:
    """Decode and prefill as the web app's Speed and Prefill cards give them: now while a request runs, else the run's
    average from the server's totals (token-weighted), else the last request's."""
    live, totals = d.get("live") or {}, d.get("totals") or {}
    last = (d.get("requests") or [{}])[0] or {}
    state = live.get("state")
    if state == "generating" and isinstance(live.get("tok_s"), (int, float)):
        dec, dec_how = live["tok_s"], "now"
    elif (dec := rate(totals.get("output_tokens"), totals.get("decode_ms"))) is not None:
        dec_how = f"run average over {totals.get('requests', 0)} requests"
    else:
        dec, dec_how = last.get("decode_tok_s"), "last request"
    read = max(0, (totals.get("prompt_tokens") or 0) - (totals.get("reused") or 0))
    if state not in (None, "idle") and isinstance(live.get("prefill_tok_s_mean"), (int, float)):
        pre, pre_how = live["prefill_tok_s_mean"], "this request"
    elif (pre := rate(read, totals.get("prompt_ms"))) is not None:
        pre_how = "run average"
    else:
        pre = rate(max(0, (last.get("prompt_tokens") or 0) - (last.get("reused") or 0)), last.get("prompt_ms"))
        pre_how = "last request"
    out = [f"Decode   {num(dec, '%.1f', ' tok/s')}" + (f"  ({dec_how})" if dec is not None else "")
           + (f"   {live['generated']} tokens so far" if state == "generating" and live.get("generated") else ""),
           f"Prefill  {num(pre, '%.0f', ' tok/s')}" + (f"  ({pre_how})" if pre is not None else "")]
    if state == "reading" and live.get("prompt_total"):
        out[-1] += f"   {live.get('prompt_read') or 0} of {live['prompt_total']} tokens read"
    return out


def screen(d: dict, url: str) -> str:
    eng, live = d.get("engine") or {}, d.get("live") or {}
    state = live.get("phase") or live.get("state") or "?"
    if live.get("loading"):
        state = f"loading {live['loading']}"
    head = f"Icarus monitor  {url}   model: {eng.get('model') or '-'}   {state}"
    lines = [head]
    if eng.get("model"):
        where = "Runs on this PC (the main PC)"
        if eng.get("model_path"):
            where += f", from {eng['model_path']}"
        experts = [h for h in d.get("helpers") or [] if h.get("role") != "image"]
        lines.append(where + (": the helpers below compute a part of its experts" if experts else ""))
    lines += speeds(d)
    lines += [""] + this_pc(d)
    helpers = d.get("helpers")
    for h in helpers or []:
        lines += [""] + helper(h)
    if not helpers:
        lines += ["", "No helper reports its load (none set up, or one older than this version)."]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between readings (default 2)")
    ap.add_argument("--once", action="store_true", help="print one reading and exit")
    a = ap.parse_args()
    url = f"http://{a.host}:{a.port}/metrics"
    live = sys.stdout.isatty() and not a.once
    try:
        while True:
            try:
                text = screen(fetch(url), f"{a.host}:{a.port}")
            except (urllib.error.URLError, OSError, ValueError) as e:
                text = f"Icarus monitor: no server answers at {url} ({getattr(e, 'reason', e)}); start the model first"
                if not live:
                    print(text, file=sys.stderr)
                    return 1
            if not live:
                print(text)
                return 0
            cols = shutil.get_terminal_size().columns
            body = "\n".join(line[:cols] for line in text.split("\n"))
            sys.stdout.write("\033[H\033[2J" + body + "\n\nCtrl+C leaves.")
            sys.stdout.flush()
            time.sleep(max(0.5, a.every))
    except KeyboardInterrupt:
        print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
