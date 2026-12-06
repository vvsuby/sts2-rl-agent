"""Audit our sim's card metadata against the decompiled STS2 game source.

Reads each ``decompiled/MegaCrit.Sts2.Core.Models.Cards/*.cs`` file, extracts
the base/canonical metadata (cost, type, rarity, target, base damage/block,
upgrade deltas), and compares it against the corresponding card produced by
our ``make_*`` factories. Reports:

  - cards present in our sim but **not** in the game (likely STS1 jetsam or
    obsolete from older game versions)
  - cards present in the game but **not** in our sim (unimplemented)
  - metadata mismatches on cards present in both (cost, damage, etc.)

Usage::

    python scripts/audit_card_metadata.py
    python scripts/audit_card_metadata.py --json > card_audit.json

The script never modifies any code -- it only prints a report.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


DECOMPILED_DIR = Path("decompiled_v0_106_1/MegaCrit/sts2/Core/Models/Cards")
if not DECOMPILED_DIR.exists():
    # Layout produced by ``ilspycmd -p -o decompiled/`` (see README).
    DECOMPILED_DIR = Path("decompiled/MegaCrit.Sts2.Core.Models.Cards")


# ----- Decompiled-side parser ------------------------------------------------

# `base(COST, CardType.X, CardRarity.Y, TargetType.Z)` -- cost can be 'X' or an int.
_BASE_RE = re.compile(
    r":\s*base\(\s*(?P<cost>-?\d+|X)\s*,\s*"
    r"CardType\.(?P<type>\w+)\s*,\s*"
    r"CardRarity\.(?P<rarity>\w+)\s*,\s*"
    r"TargetType\.(?P<target>\w+)\s*\)"
)
_DAMAGE_RE = re.compile(r"new\s+DamageVar\((?P<n>\d+(?:\.\d+)?)m?")
_BLOCK_RE = re.compile(r"new\s+BlockVar\((?P<n>\d+(?:\.\d+)?)m?")
_POWER_VAR_RE = re.compile(r"new\s+PowerVar<(?P<power>\w+)>\((?P<n>\d+(?:\.\d+)?)m?")
_UPGRADE_DMG_RE = re.compile(
    r"base\.DynamicVars\.Damage\.UpgradeValueBy\((?P<n>-?\d+(?:\.\d+)?)m?"
)
_UPGRADE_BLK_RE = re.compile(
    r"base\.DynamicVars\.Block\.UpgradeValueBy\((?P<n>-?\d+(?:\.\d+)?)m?"
)
_UPGRADE_COST_RE = re.compile(
    r"BaseCostUpgradeTo\((?P<n>-?\d+)\)"
)


def parse_decompiled_card(path: Path) -> dict[str, Any] | None:
    """Return ``{cost,type,rarity,target,damage,block,upg_damage,upg_block,upg_cost,...}``
    or ``None`` if the file doesn't look like a card model file (e.g. an
    inherited base class)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m = _BASE_RE.search(text)
    if m is None:
        return None
    cost_str = m.group("cost")
    cost = -1 if cost_str == "X" else int(cost_str)
    out: dict[str, Any] = {
        "name": path.stem,
        "cost": cost,
        "type": m.group("type"),
        "rarity": m.group("rarity"),
        "target": m.group("target"),
        "damage": None,
        "block": None,
        "power_var": None,
        "upg_damage_delta": 0.0,
        "upg_block_delta": 0.0,
        "upg_cost": None,
    }
    dm = _DAMAGE_RE.search(text)
    if dm:
        out["damage"] = float(dm.group("n"))
    bm = _BLOCK_RE.search(text)
    if bm:
        out["block"] = float(bm.group("n"))
    pm = _POWER_VAR_RE.search(text)
    if pm:
        out["power_var"] = (pm.group("power"), float(pm.group("n")))
    udm = _UPGRADE_DMG_RE.search(text)
    if udm:
        out["upg_damage_delta"] = float(udm.group("n"))
    ubm = _UPGRADE_BLK_RE.search(text)
    if ubm:
        out["upg_block_delta"] = float(ubm.group("n"))
    ucm = _UPGRADE_COST_RE.search(text)
    if ucm:
        out["upg_cost"] = int(ucm.group("n"))
    return out


# ----- Sim-side extractor ----------------------------------------------------

# Map game's CamelCase card name to our enum SNAKE_CASE. e.g.
# PommelStrike -> POMMEL_STRIKE. Some special cases need an alias table below.
def camel_to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z][a-z])|(?<=[a-z])(?=[A-Z])", "_", name).upper()


# Game --> our enum overrides for names that don't follow the simple rule.
NAME_OVERRIDES: dict[str, str] = {
    # add here when audit reports mismatches that are really naming differences
    "Strike": "STRIKE_IRONCLAD",  # default; will be overridden below per character
    "Defend": "DEFEND_IRONCLAD",
    "Bash": "BASH",
    "AscendersBane": "ASCENDERS_BANE",
}


def collect_sim_cards() -> dict[str, dict[str, Any]]:
    """Walk every ``make_<card>`` factory in our cards modules and return a
    dict keyed by CardId name (e.g. ``"ANGER"``)."""
    sys.path.insert(0, str(Path.cwd()))
    # Trigger registry imports.
    import sts2_env  # noqa: F401
    from sts2_env.core.enums import CardId, CardType, CardRarity, TargetType  # noqa: F401
    from sts2_env.cards import factory

    out: dict[str, dict[str, Any]] = {}
    for cid in CardId:
        try:
            base = factory.create_card(cid, upgraded=False)
            upg = factory.create_card(cid, upgraded=True)
        except Exception:
            continue
        out[cid.name] = {
            "cost": base.cost,
            "type": base.card_type.name,
            "rarity": base.rarity.name,
            "target": base.target_type.name,
            "damage": base.base_damage,
            "block": base.base_block,
            "upg_cost": upg.cost if upg.cost != base.cost else None,
            "upg_damage": upg.base_damage,
            "upg_block": upg.base_block,
        }
    return out


# ----- Compare ---------------------------------------------------------------

# Map game's CardType / CardRarity / TargetType strings to our enum names.
_TYPE_MAP = {
    "Attack": "ATTACK",
    "Skill": "SKILL",
    "Power": "POWER",
    "Status": "STATUS",
    "Curse": "CURSE",
    "Quest": "QUEST",
}
_RARITY_MAP = {
    "Basic": "BASIC",
    "Starter": "BASIC",
    "Common": "COMMON",
    "Uncommon": "UNCOMMON",
    "Rare": "RARE",
    "Special": "SPECIAL",
    "Curse": "CURSE",
    "Ancient": "ANCIENT",
    "Status": "STATUS",
    "Event": "EVENT",
    "Quest": "QUEST",
    # ``Token`` is a new rarity in STS2 for transient resource cards
    # (e.g. Fuel, GiantRock). We use STATUS for the same role; flag for review.
    "Token": "STATUS",
}
_TARGET_MAP = {
    "None": "NONE",
    "Self": "SELF",
    "AnyEnemy": "ANY_ENEMY",
    "AllEnemies": "ALL_ENEMIES",
    "RandomEnemy": "RANDOM_ENEMY",
    "AnyAlly": "ANY_ALLY",
    "AllAllies": "ALL_ALLIES",
    "SelfAndEnemies": "SELF_AND_ENEMIES",
}


def map_game_to_sim_name(game_name: str, sim_keys: set[str]) -> str | None:
    """Find the matching sim CardId name for a game card name."""
    if game_name in NAME_OVERRIDES and NAME_OVERRIDES[game_name] in sim_keys:
        return NAME_OVERRIDES[game_name]
    snake = camel_to_snake(game_name)
    if snake in sim_keys:
        return snake
    # Try ``X_CARD`` -- many sim CardId enum values append ``_CARD`` to avoid
    # shadowing pre-existing Python keywords / our own enum members.
    if snake + "_CARD" in sim_keys:
        return snake + "_CARD"
    # try removing common card-suffix words from game name
    for suffix in ("Card",):
        if game_name.endswith(suffix):
            stripped = camel_to_snake(game_name[: -len(suffix)])
            if stripped in sim_keys:
                return stripped
            if stripped + "_CARD" in sim_keys:
                return stripped + "_CARD"
    return None


def compare(game: dict[str, Any], sim: dict[str, Any]) -> list[str]:
    """Return a list of mismatched field descriptions."""
    diffs: list[str] = []

    if game["cost"] != sim["cost"]:
        diffs.append(f"cost: game={game['cost']} sim={sim['cost']}")
    g_type = _TYPE_MAP.get(game["type"], game["type"])
    if g_type != sim["type"]:
        diffs.append(f"type: game={game['type']} sim={sim['type']}")
    g_rarity = _RARITY_MAP.get(game["rarity"], game["rarity"])
    if g_rarity != sim["rarity"]:
        diffs.append(f"rarity: game={game['rarity']} sim={sim['rarity']}")
    g_target = _TARGET_MAP.get(game["target"], game["target"])
    if g_target != sim["target"]:
        diffs.append(f"target: game={game['target']} sim={sim['target']}")
    # Damage / block
    if game["damage"] is not None:
        sim_dmg = sim["damage"]
        if sim_dmg is None or int(game["damage"]) != int(sim_dmg):
            diffs.append(f"damage: game={int(game['damage'])} sim={sim_dmg}")
    if game["block"] is not None:
        sim_blk = sim["block"]
        if sim_blk is None or int(game["block"]) != int(sim_blk):
            diffs.append(f"block: game={int(game['block'])} sim={sim_blk}")
    # Upgrade damage delta
    if game["damage"] is not None and game["upg_damage_delta"]:
        expected_upg = int(game["damage"]) + int(game["upg_damage_delta"])
        if sim["upg_damage"] != expected_upg:
            diffs.append(
                f"upg_damage: game={int(game['damage'])}+{int(game['upg_damage_delta'])}={expected_upg} sim={sim['upg_damage']}"
            )
    if game["block"] is not None and game["upg_block_delta"]:
        expected_upg = int(game["block"]) + int(game["upg_block_delta"])
        if sim["upg_block"] != expected_upg:
            diffs.append(
                f"upg_block: game={int(game['block'])}+{int(game['upg_block_delta'])}={expected_upg} sim={sim['upg_block']}"
            )
    if game["upg_cost"] is not None:
        if sim["upg_cost"] != game["upg_cost"]:
            diffs.append(f"upg_cost: game={game['upg_cost']} sim={sim['upg_cost']}")
    return diffs


# ----- Main ------------------------------------------------------------------


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p.add_argument(
        "--only-mismatches", action="store_true",
        help="Skip cards that match cleanly; report only diffs/missing.",
    )
    args = p.parse_args(argv)

    if not DECOMPILED_DIR.exists():
        print(f"ERROR: {DECOMPILED_DIR} not found.", file=sys.stderr)
        return 2

    # 1) Parse decompiled cards.
    game_cards: dict[str, dict[str, Any]] = {}
    for cs in sorted(DECOMPILED_DIR.glob("*.cs")):
        parsed = parse_decompiled_card(cs)
        if parsed is not None:
            game_cards[parsed["name"]] = parsed

    # 2) Collect sim cards.
    sim_cards = collect_sim_cards()
    sim_keys = set(sim_cards.keys())

    # 3) Map game --> sim
    matched: list[tuple[str, str, list[str]]] = []
    in_game_only: list[str] = []
    used_sim_keys: set[str] = set()
    for gname in sorted(game_cards):
        skey = map_game_to_sim_name(gname, sim_keys)
        if skey is None:
            in_game_only.append(gname)
            continue
        used_sim_keys.add(skey)
        diffs = compare(game_cards[gname], sim_cards[skey])
        matched.append((gname, skey, diffs))

    in_sim_only = sorted(sim_keys - used_sim_keys)

    # 4) Report.
    if args.json:
        json.dump({
            "game_card_count": len(game_cards),
            "sim_card_count": len(sim_keys),
            "matched_count": len(matched),
            "matched_clean": sum(1 for _, _, d in matched if not d),
            "matched_diffs": [
                {"game": g, "sim": s, "diffs": d}
                for g, s, d in matched if d
            ],
            "in_game_only": in_game_only,
            "in_sim_only": in_sim_only,
        }, sys.stdout, indent=2, ensure_ascii=False)
        return 0

    clean = sum(1 for _, _, d in matched if not d)
    print("=" * 70)
    print("STS2 CARD METADATA AUDIT")
    print("=" * 70)
    print(f"  game cards parsed:    {len(game_cards)}")
    print(f"  sim cards built:      {len(sim_keys)}")
    print(f"  matched (clean):      {clean}")
    print(f"  matched (mismatch):   {len(matched) - clean}")
    print(f"  game-only (missing):  {len(in_game_only)}")
    print(f"  sim-only (legacy):    {len(in_sim_only)}")
    print()

    diff_count = 0
    for gname, skey, diffs in matched:
        if not diffs and args.only_mismatches:
            continue
        if diffs:
            diff_count += 1
            print(f"  [DIFF] {gname} -> {skey}")
            for d in diffs:
                print(f"           {d}")
        elif not args.only_mismatches:
            print(f"  [ok]   {gname} -> {skey}")
    print()
    print(f"  -- in game but not sim ({len(in_game_only)}) --")
    for g in in_game_only:
        print(f"    {g}")
    print()
    print(f"  -- in sim but not game ({len(in_sim_only)}) --")
    for s in in_sim_only:
        print(f"    {s}")
    print()
    return 0 if diff_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
