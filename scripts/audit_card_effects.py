"""Dump every Ironclad card with a quick summary of its mechanical category
+ effect-function body, so a STS2-veteran reviewer can spot mismatches with
the live game.

Categorises by hook usage:
- ON_PLAY       : has @register_effect (regular OnPlay)
- TURN_START    : @register_turn_start_hook (e.g. some powers)
- TURN_END_HAND : @register_turn_end_in_hand_hook (Burn, Wither, Beckon)
- PILE_OPS      : effect_fn body mentions draw/discard/exhaust pile keywords
- POWERS        : applies a power (apply_power_to)
- SEQUENCE      : combat_vars or replay_count_bonus / per-play state
- SIMPLE        : straight damage/block, no special hook

Usage::

    python scripts/audit_card_effects.py
    python scripts/audit_card_effects.py --module silent
    python scripts/audit_card_effects.py --only-special  # skip pure attack/block
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


_PILE_KEYWORDS = (
    "draw_pile", "discard_pile", "exhaust_pile", "add_card_to_discard",
    "add_card_to_draw", "hand", "play_top_card", "auto_play_from_draw",
    "search_pile", "FromDeck", "FromDiscard", "FromHand", "FromExhaust",
)
_POWER_REGEX = re.compile(r"apply_power_to\([^)]*PowerId\.([A-Z_]+)")
_DAMAGE_REGEX = re.compile(r"calculate_damage|apply_damage|deal_damage")
_BLOCK_REGEX = re.compile(r"_gain_block|gain_block|\.gain_block")
_EFFECT_VARS_REGEX = re.compile(r"effect_vars\.get\(['\"]([^'\"]+)['\"]")
_COMBAT_VARS_REGEX = re.compile(r"combat_vars")
_SELF_DAMAGE_REGEX = re.compile(r"_self_hp_loss|deal_damage\(.*target=owner")


def categorise(body: str) -> list[str]:
    cats = []
    if any(k in body for k in _PILE_KEYWORDS):
        cats.append("PILE_OPS")
    if _POWER_REGEX.search(body):
        cats.append("POWERS")
    if _COMBAT_VARS_REGEX.search(body):
        cats.append("SEQUENCE")
    if _SELF_DAMAGE_REGEX.search(body):
        cats.append("SELF_DMG")
    if _DAMAGE_REGEX.search(body) and "PILE_OPS" not in cats:
        cats.append("ATTACK")
    if _BLOCK_REGEX.search(body):
        cats.append("BLOCK")
    if not cats:
        cats.append("UNKNOWN")
    return cats


def parse_module(path: Path):
    """Yield (card_id, category_list, body_excerpt, hooks_used)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    # Split into top-level function blocks by `^def ` and look for the
    # @register_effect / @register_turn_*_hook decorators that precede them.
    lines = text.splitlines()
    # Find all decorator/function combos
    n = len(lines)
    i = 0
    cards: dict[str, dict] = {}
    while i < n:
        line = lines[i]
        if line.lstrip().startswith("@register_effect(CardId."):
            m = re.search(r"@register_effect\(CardId\.([A-Z_]+)", line)
            if m:
                cid = m.group(1)
                # Find the function definition line
                j = i + 1
                while j < n and not lines[j].lstrip().startswith("def "):
                    j += 1
                # Body is until the next blank-then-non-indent or @register
                k = j + 1
                body_lines: list[str] = []
                while k < n:
                    L = lines[k]
                    if (
                        L.startswith("def ")
                        or L.startswith("@register_")
                        or L.startswith("class ")
                        or (L and not L.startswith(" ") and not L.startswith("\t") and not L.startswith("#"))
                    ):
                        break
                    body_lines.append(L)
                    k += 1
                body = "\n".join(body_lines).strip()
                cards.setdefault(cid, {"body": body, "hooks": []})["body"] = body
                cards[cid]["hooks"].append("ON_PLAY")
        elif line.lstrip().startswith("@register_turn_end_in_hand_hook(CardId."):
            m = re.search(r"@register_turn_end_in_hand_hook\(CardId\.([A-Z_]+)", line)
            if m:
                cards.setdefault(m.group(1), {"body": "", "hooks": []})["hooks"].append("TURN_END_HAND")
        elif line.lstrip().startswith("@register_turn_start_hook(CardId."):
            m = re.search(r"@register_turn_start_hook\(CardId\.([A-Z_]+)", line)
            if m:
                cards.setdefault(m.group(1), {"body": "", "hooks": []})["hooks"].append("TURN_START")
        i += 1
    return cards


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", type=str, default="ironclad")
    p.add_argument("--only-special", action="store_true",
                   help="Skip cards whose only category is ATTACK/BLOCK.")
    p.add_argument("--max-body-chars", type=int, default=400)
    args = p.parse_args(argv)

    sim_path = Path(f"sts2_env/cards/{args.module}.py")
    if not sim_path.exists():
        # Try status.py fallback
        if args.module == "status":
            sim_path = Path("sts2_env/cards/status.py")
        else:
            print(f"ERROR: {sim_path} not found", file=sys.stderr)
            return 2

    cards = parse_module(sim_path)
    print(f"=== {args.module}.py: {len(cards)} cards ===\n")

    # Group by category
    by_cat: dict[str, list[str]] = {}
    detailed = []
    for cid, info in sorted(cards.items()):
        body = info["body"]
        cats = categorise(body)
        if args.only_special and set(cats) <= {"ATTACK", "BLOCK"}:
            continue
        cat_str = "+".join(cats)
        by_cat.setdefault(cat_str, []).append(cid)
        body_short = body[: args.max_body_chars]
        if len(body) > args.max_body_chars:
            body_short += "\n        ... (truncated)"
        detailed.append((cid, cats, info["hooks"], body_short))

    print("--- Category counts ---")
    for cat, lst in sorted(by_cat.items(), key=lambda x: -len(x[1])):
        print(f"  {cat:30s} {len(lst):3d}  {', '.join(lst[:6])}{'...' if len(lst) > 6 else ''}")
    print()

    print(f"--- Detail dump ({len(detailed)} cards) ---\n")
    for cid, cats, hooks, body in detailed:
        hk = " " + "+".join(hooks) if hooks else ""
        print(f"[{'+'.join(cats)}{hk}] {cid}")
        for ln in body.splitlines():
            print(f"    {ln}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
