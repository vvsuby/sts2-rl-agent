"""Audit monster names: which sim creators don't exist in the game any more,
and which game monsters are unimplemented.

Detail comparison (HP, AI patterns) is intentionally out of scope -- those
require parsing AscensionHelper expressions and monster-move state machines.
The name list alone surfaces the high-impact issue (e.g. Doormaker is a
known STS1 jetsam name still wired into our sim).

Usage::

    python scripts/audit_monster_metadata.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DECOMPILED_DIR = Path("decompiled_v0_106_1/MegaCrit/sts2/Core/Models/Monsters")
if not DECOMPILED_DIR.exists():
    # Layout produced by ``ilspycmd -p -o decompiled/`` (see README).
    DECOMPILED_DIR = Path("decompiled/MegaCrit.Sts2.Core.Models.Monsters")
SIM_MONSTER_DIR = Path("sts2_env/monsters")


def camel_to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z][a-z])|(?<=[a-z])(?=[A-Z])", "_", name).lower()


def collect_game_monsters() -> set[str]:
    out: set[str] = set()
    for cs in DECOMPILED_DIR.glob("*.cs"):
        # Skip nested ``Mocks`` dir.
        if cs.parent.name == "Mocks":
            continue
        name = cs.stem
        out.add(name)
    return out


def collect_sim_monsters() -> set[str]:
    """Find every ``def create_<name>(`` in sts2_env/monsters/*.py."""
    out: set[str] = set()
    pat = re.compile(r"^def\s+create_([a-z][a-z0-9_]*)\s*\(", re.M)
    for py in SIM_MONSTER_DIR.glob("*.py"):
        text = py.read_text(encoding="utf-8", errors="replace")
        for m in pat.finditer(text):
            out.add(m.group(1))
    return out


def main() -> int:
    if not DECOMPILED_DIR.exists():
        print(f"ERROR: {DECOMPILED_DIR} not found", file=sys.stderr)
        return 2
    game = collect_game_monsters()
    sim = collect_sim_monsters()

    # Normalise: convert game CamelCase to snake_case for comparison.
    game_snake = {camel_to_snake(g): g for g in game}

    matched = sorted(sim & set(game_snake))
    in_sim_only = sorted(s for s in sim if s not in game_snake)
    in_game_only = sorted(g for s, g in game_snake.items() if s not in sim)

    print("=" * 70)
    print("STS2 MONSTER NAME AUDIT")
    print("=" * 70)
    print(f"  game monsters parsed: {len(game)}")
    print(f"  sim creators found:   {len(sim)}")
    print(f"  matched names:        {len(matched)}")
    print(f"  in sim only (legacy): {len(in_sim_only)}")
    print(f"  in game only (gap):   {len(in_game_only)}")
    print()
    print(f"  -- in sim but NOT in game (likely STS1 jetsam) ({len(in_sim_only)}) --")
    for s in in_sim_only:
        print(f"    {s}")
    print()
    print(f"  -- in game but NOT in sim ({len(in_game_only)}) --")
    for g in in_game_only:
        print(f"    {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
