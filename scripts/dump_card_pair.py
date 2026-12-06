"""Print side-by-side: our sim's effect_fn for a card and the decompiled
v0.106.1 OnPlay/OnUpgrade body for the same card. Lets the reviewer (or me)
quickly compare without juggling files.

Usage::

    python scripts/dump_card_pair.py Anger Bash Bloodletting
    python scripts/dump_card_pair.py --category common
    python scripts/dump_card_pair.py --all-ironclad
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


SIM_PATH = Path("sts2_env/cards/ironclad.py")
DECOMPILE_DIR = Path("decompiled_v0_106_1/MegaCrit/sts2/Core/Models/Cards")
if not DECOMPILE_DIR.exists():
    # Layout produced by ``ilspycmd -p -o decompiled/`` (see README).
    DECOMPILE_DIR = Path("decompiled/MegaCrit.Sts2.Core.Models.Cards")


# Map: our sim CardId-snake -> decompile CamelCase filename (no .cs).
def snake_to_camel(s: str) -> str:
    # "POMMEL_STRIKE" -> "PommelStrike"
    return "".join(p.capitalize() for p in s.split("_"))


def find_sim_effect(card_snake: str) -> tuple[str, str] | None:
    """Return (effect_fn_body, make_fn_body) or None."""
    text = SIM_PATH.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    n = len(lines)
    eff_body = None
    make_body = None
    # Find @register_effect(CardId.X)
    for i in range(n):
        if f"@register_effect(CardId.{card_snake})" in lines[i]:
            # next def is the effect fn
            j = i + 1
            while j < n and not lines[j].lstrip().startswith("def "):
                j += 1
            k = j + 1
            body: list[str] = [lines[j]]
            while k < n:
                L = lines[k]
                if L.startswith(("def ", "@register_", "class ")) or (
                    L and not L.startswith(" ") and not L.startswith("\t") and not L.startswith("#")
                ):
                    break
                body.append(L)
                k += 1
            eff_body = "\n".join(body).rstrip()
            break
    # Find def make_<card_snake_lower>(
    snake_lower = card_snake.lower()
    for i in range(n):
        if lines[i].lstrip().startswith(f"def make_{snake_lower}("):
            k = i + 1
            body = [lines[i]]
            while k < n:
                L = lines[k]
                if L.startswith(("def ", "@register_", "class ")) or (
                    L and not L.startswith(" ") and not L.startswith("\t") and not L.startswith("#")
                ):
                    break
                body.append(L)
                k += 1
            make_body = "\n".join(body).rstrip()
            break
    if eff_body is None and make_body is None:
        return None
    return (eff_body or "(no effect fn)", make_body or "(no make fn)")


def find_decompile_card(card_camel: str) -> str | None:
    """Return the relevant body of the decompiled .cs file or None."""
    f = DECOMPILE_DIR / f"{card_camel}.cs"
    if not f.exists():
        # Try a couple of common suffix variants
        for suffix in ("Card", "_Card"):
            f2 = DECOMPILE_DIR / f"{card_camel}{suffix}.cs"
            if f2.exists():
                f = f2
                break
        else:
            return None
    text = f.read_text(encoding="utf-8", errors="replace")
    # Extract: base() constructor + CanonicalVars + OnPlay + OnUpgrade
    out_lines: list[str] = []
    capture_methods = ("OnPlay", "OnUpgrade", "OnTurnEnd", "OnDraw", "OnDiscarded",
                       "CanonicalVars", "OnDealtDamage", "OnExhausted")
    in_method = False
    brace_depth = 0
    for line in text.splitlines():
        stripped = line.strip()
        # Detect base() constructor argument line (cost/type/rarity/target)
        if stripped.startswith(": base("):
            out_lines.append(line)
            continue
        if any(m in line for m in capture_methods) and ("override" in line or "=>" in line):
            in_method = True
            brace_depth = 0
            out_lines.append(line)
            continue
        if in_method:
            out_lines.append(line)
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0 and ("}" in line or ";" in line):
                in_method = False
                out_lines.append("")
    if not out_lines:
        return text[:1000]  # fallback
    return "\n".join(out_lines)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cards", nargs="*", help="Snake-case CardIds (ANGER, BASH, ...).")
    args = p.parse_args(argv)
    if not args.cards:
        p.print_help()
        return 1
    for card in args.cards:
        snake = card.upper()
        camel = snake_to_camel(snake)
        # CARD suffix handling for sim-side ALIASES
        try_decompile = [camel, camel.removesuffix("Card")]
        decomp_body = None
        for c in try_decompile:
            decomp_body = find_decompile_card(c)
            if decomp_body:
                used_camel = c
                break
        else:
            used_camel = camel
        sim_pair = find_sim_effect(snake)

        print("========================================")
        print(f" CARD: {snake}  (decompile: {used_camel}.cs)")
        print("========================================")
        print()
        print(f"--- SIM ({SIM_PATH}) ---")
        if sim_pair is None:
            print("  (not found in ironclad.py)")
        else:
            eff_body, make_body = sim_pair
            print(make_body)
            print()
            print(eff_body)
        print()
        print(f"--- DECOMPILE ({DECOMPILE_DIR}/{used_camel}.cs) ---")
        if decomp_body is None:
            print("  (not found in decompile)")
        else:
            print(decomp_body)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
