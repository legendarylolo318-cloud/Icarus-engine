# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/conversation_cache_size.py - the conversation cache budget on a PC with a lot of RAM.

Upstream 6c3f3fbb4 (#7044).

Both engines size the RAM that holds parked conversations themselves when no `--conversation-cache-mib` is given: 40 %
of the RAM free once the model is loaded, at most 8192 MiB (include/strata/core/conversation_memory.hpp, #3493).  One
conversation above about 490,000 tokens never fits in 8 GiB, whatever the RAM, so an agent session that long reads its
whole prompt again on every turn.

This lifts that cap on a PC that has the RAM, without an engine change: the same rule with the cap replaced by a share
of the PC's RAM, passed as the engine's own `--conversation-cache-mib` at the start (server.py engine_args).  It only
ever raises the budget: whatever it cannot show to be above the engine's 8 GiB it leaves to the engine (no option), so
a PC of 32 GiB or less, a model that fills the RAM, an unreadable RAM figure and every explicit setting behave as
before.

  budget = min(40 % of (free RAM now - the model's files - slack - the RAM floor), 25 % of the PC's RAM, 128 GiB)

The free RAM is read before the model loads, so the model's files (the most they can take) come off it; the engine's
own gate (`--conversation-cache-min-free-mib`, 2560 MiB) still refuses a park that would leave less than the floor free.
XESTRATA_NO_AUTO_CONVERSATION_CACHE=1 leaves the sizing to the engine.
"""
from __future__ import annotations

import re
from pathlib import Path

from serve import envvars, hardware

ENGINE_AUTO_CAP_MIB = 8192        # the engine's own cap: nothing at or below it is worth an option
SHARE_OF_FREE = 0.40              # the engine's share of the RAM left above its floor
SHARE_OF_TOTAL = 0.25             # never more than this share of the PC's RAM
CEILING_MIB = 131072              # 128 GiB
MODEL_SLACK_MIB = 4096            # K/V, scratch and the system's share beside the model's files
DEFAULT_FLOOR_MIB = 2560          # the engines' --conversation-cache-min-free-mib default
STEP_MIB = 256
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def budget_mib(total_mib: float, free_mib: float, model_mib: float, floor_mib: float = DEFAULT_FLOOR_MIB) -> int | None:
    """The budget in MiB when it is above what the engine picks on its own, else None (leave it to the engine)."""
    if total_mib <= 0 or free_mib <= 0:
        return None
    left = free_mib - max(0.0, model_mib) - MODEL_SLACK_MIB - max(0.0, floor_mib)
    if left <= 0:
        return None
    mib = int(min(left * SHARE_OF_FREE, total_mib * SHARE_OF_TOTAL, CEILING_MIB))
    mib -= mib % STEP_MIB
    return mib if mib > ENGINE_AUTO_CAP_MIB else None


def _value(args: list, name: str) -> str | None:
    for i in range(len(args) - 2, -1, -1):
        if args[i] == name:
            return str(args[i + 1])
    return None


def _files(path: str) -> list[Path]:
    """A model file and, for the first shard of a split GGUF (`-00001-of-0000N.gguf`), every shard of it."""
    p = Path(path)
    m = _SHARD.search(p.name)
    if not m:
        return [p]
    n = int(m.group(2))
    stem = p.name[:m.start()]
    return [p.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def model_mib(args: list) -> float:
    """The size of the model's files named by `--native` (every shard of a split GGUF), in MiB: the most RAM the model
    can take.  A file that cannot be read counts 0."""
    path = _value(list(args), "--native")
    if not path:
        return 0.0
    size = 0
    for f in _files(path):
        try:
            size += f.stat().st_size
        except OSError:
            pass
    return size / (1 << 20)


def wanted(args: list) -> bool:
    """False when the start sets the cache itself or turns conversation parking off (`--conversation-cache-mib`,
    `--prompt-cache 0`, `--conversation-cache-slots 0`): such a start is not touched."""
    if "--conversation-cache-mib" in args:
        return False
    for flag in ("--prompt-cache", "--conversation-cache-slots"):
        value = _value(args, flag)
        if value is not None and value.strip() in ("0", ""):
            return False
    return True


def host_ram_mib() -> tuple[float, float]:
    """(total, available) MiB of this PC's RAM; (0, 0) when unknown."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / (1 << 20), vm.available / (1 << 20)
    except Exception:  # noqa: BLE001 - psutil missing: /proc/meminfo, else leave it to the engine
        pass
    try:
        info = {}
        for line in hardware.proc_text("meminfo").splitlines():
            k, _, v = line.partition(":")
            info[k] = int(v.split()[0]) / 1024.0
        return info["MemTotal"], info["MemAvailable"]
    except (OSError, KeyError, IndexError, ValueError):
        return 0.0, 0.0


def args_with_budget(args: list, *, ram: tuple[float, float] | None = None, say=None) -> list:
    """`args` with `--conversation-cache-mib N` added when N is above the engine's 8 GiB and the start did not set it;
    else `args` as they are.  `ram` is (total, available) MiB (tests; default: this PC).  `say` gets the one line that
    tells the person what was set."""
    if envvars.get("NO_AUTO_CONVERSATION_CACHE") == "1" or not wanted(list(args)):
        return args
    total, free = ram if ram is not None else host_ram_mib()
    floor = _value(list(args), "--conversation-cache-min-free-mib")
    try:
        floor_mib = float(floor) if floor is not None else DEFAULT_FLOOR_MIB
    except ValueError:
        floor_mib = DEFAULT_FLOOR_MIB
    mib = budget_mib(total, free, model_mib(args), floor_mib)
    if mib is None:
        return args
    if say:
        say(f"conversation cache: {mib} MiB of this PC's {total / 1024:.0f} GiB of RAM (the engine alone stops at "
            f"{ENGINE_AUTO_CAP_MIB} MiB); the engine still keeps its RAM floor free. \"conversation_cache_mib\" in "
            "the run config sets it, 0 turns it off")
    return [*args, "--conversation-cache-mib", str(mib)]
