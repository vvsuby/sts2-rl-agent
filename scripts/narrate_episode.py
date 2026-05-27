"""Play one episode with a trained model and narrate it turn-by-turn.

Unlike :mod:`demo_episode` (which prints raw ANSI render dumps), this script
formats each step as a human-readable game log: per-floor encounter, hand
contents, cards played in order, enemy intents, card-reward picks, etc.

Example::

    python scripts/narrate_episode.py output/run_act1_deck_v2_3M/final_model.zip \\
        --max-acts 1 --reward-shaping --include-deck-features --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from sts2_env.core.enums import IntentType
from sts2_env.gym_env.observation import INTENT_TYPES


# Card target heuristics for narration (avoid importing TargetType everywhere).
def _card_targets_enemy(card) -> bool:
    from sts2_env.core.enums import TargetType
    return card.target_type in (TargetType.ANY_ENEMY, TargetType.RANDOM_ENEMY)


def _relic_description(relic_id_str: str) -> str:
    """Look up the docstring of a relic by its name (e.g. 'ARCANE_SCROLL').

    Returns the first non-empty line of the relic class docstring, or '' if
    not found. Used to inline relic effects in narration.
    """
    try:
        from sts2_env.relics.base import RelicId, RelicInstance
        # Walk registered relics — each subclass has a class-level relic_id
        for cls in RelicInstance.__subclasses__():
            rid = getattr(cls, "relic_id", None)
            if rid is None:
                continue
            if rid.name == relic_id_str:
                doc = (cls.__doc__ or "").strip()
                return doc.splitlines()[0] if doc else ""
    except Exception:
        return ""
    return ""


def _event_option_category(option_id: str) -> str:
    """Map an event option_id to a short tag (POS / NEU / NEG) for skim-readability.

    Neow options use ``positive_N`` / ``cursed`` IDs; other events use ad-hoc
    names so we just return '' for unrecognised patterns.
    """
    if option_id.startswith("positive"):
        return "POS"
    if option_id == "cursed" or "cursed" in option_id:
        return "NEG"
    if option_id.startswith("neutral"):
        return "NEU"
    return ""


def _clean_card_name(card_id) -> str:
    """Strip color suffixes for readability (e.g. StrikeIronclad -> Strike)."""
    name = card_id.name.title().replace("_", "")
    for suffix in ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent", "Colorless"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _fmt_card(card) -> str:
    """Compact card label: 'Bash(c2,d8)' or 'Defend+(c1,b8)'.

    Includes enchantment markers (Spiral, Glam, etc.) because they affect
    play count and damage -- a Strike with Spiral plays twice, so its
    "d6" can hit for 12 (or 2 against Slippery 9).
    """
    name = _clean_card_name(card.card_id)
    parts = [f"c{card.cost}"]
    if card.base_damage:
        parts.append(f"d{card.base_damage}")
    if card.base_block:
        parts.append(f"b{card.base_block}")
    enchants = getattr(card, "enchantments", None) or {}
    for ench_name, ench_amount in enchants.items():
        if ench_amount:
            parts.append(f"{ench_name}={ench_amount}")
    # base_replay_count: permanent replay-count buff from potions like
    # SoldiersStew. Plays the card 1+N times each play.
    replay = getattr(card, "base_replay_count", 0)
    if replay:
        parts.append(f"replay={replay}")
    upgrade = "+" if card.upgraded else ""
    return f"{name}{upgrade}({','.join(parts)})"


def _fmt_creature(creature) -> str:
    name = creature.monster_id or "Player"
    base = f"{name}(HP {creature.current_hp}/{creature.max_hp} blk {creature.block}"
    # Surface non-trivial powers so the user can see why damage is reduced
    # (Slippery/Plating/Intangible) or why HP keeps refilling (Illusion).
    powers_obj = getattr(creature, "powers", None) or {}
    # Only MINION is plumbing-internal; everything else (including STRENGTH)
    # should be surfaced -- intent text shows base damage and hides STR,
    # which makes "boss hit me for 18 when intent said 6x2" mysterious.
    skip = {"MINION"}
    parts = []
    for pid, p in powers_obj.items():
        name = getattr(getattr(pid, "name", None), "title", lambda: str(pid))() if hasattr(pid, "name") else str(pid)
        if hasattr(pid, "name"):
            name = pid.name
        if name in skip:
            continue
        amount = getattr(p, "amount", None)
        parts.append(f"{name}{('=' + str(amount)) if amount and amount != 1 else ''}")
    if parts:
        base += " " + ",".join(parts)
    return base + ")"


def _fmt_intent(combat, enemy) -> str:
    ai = combat.enemy_ais.get(enemy.combat_id)
    if ai is None or not enemy.is_alive:
        return ""
    move = ai.current_move
    if not move.intents:
        return move.move_name or "?"
    intent = move.intents[0]
    bits = [intent.intent_type.name]
    if intent.damage:
        if intent.hits > 1:
            bits.append(f"{intent.damage}x{intent.hits}")
        else:
            bits.append(str(intent.damage))
    return " ".join(bits)


def _describe_combat_action(combat, action_int, layout):
    """Translate a combat action int into a human description; returns (kind, text).

    kind: "play", "end_turn", "potion", "choice"
    """
    from sts2_env.gym_env.action_space import (
        action_to_card_and_target, action_to_potion_and_target, is_potion_action,
    )
    from sts2_env.core.constants import ACTION_END_TURN

    local = action_int - layout.combat_start
    if combat is None:
        return "noop", f"action={action_int}"
    if combat.pending_choice is not None:
        if local == 0:
            prompt = combat.pending_choice.prompt or "<no prompt>"
            return "choice", f"confirm choice ({prompt})"
        idx = local - 1
        if idx < combat.pending_choice.num_options:
            opt = combat.pending_choice.options[idx]
            cname = _clean_card_name(opt.card.card_id)
            if opt.card.upgraded:
                cname += "+"
            return "choice", f"toggle {cname} (from {opt.source_pile})"
        return "choice", f"choose option {idx}"
    if local == ACTION_END_TURN:
        return "end_turn", "END TURN"
    if is_potion_action(local):
        slot, target_idx = action_to_potion_and_target(local)
        potion = combat.potions[slot] if slot is not None and slot < len(combat.potions) else None
        pname = potion.potion_id if potion is not None else f"slot{slot}"
        tgt = ""
        if target_idx is not None and target_idx < len(combat.enemies):
            tgt = f" -> {combat.enemies[target_idx].monster_id}"
        return "potion", f"use potion {pname}{tgt}"
    hand_idx, target_idx = action_to_card_and_target(local)
    if hand_idx is None or hand_idx >= len(combat.hand):
        return "noop", f"invalid play (hand_idx={hand_idx})"
    card = combat.hand[hand_idx]
    # Only show enemy target arrow for cards that actually target a single enemy.
    # Self/None/AllEnemies cards should not include "-> ENEMY" since the
    # target_idx in the action is just a placeholder slot.
    from sts2_env.core.enums import TargetType
    is_single_enemy = card.target_type in (TargetType.ANY_ENEMY, TargetType.RANDOM_ENEMY)
    if is_single_enemy and target_idx is not None and target_idx < len(combat.enemies):
        target = combat.enemies[target_idx].monster_id
        return "play", f"play {_fmt_card(card)} -> {target}"
    return "play", f"play {_fmt_card(card)}"


def _describe_card_reward_action(actions, action_int, layout):
    """Translate a card-reward phase action to a description.

    Returns a string like 'pick PerfectedStrike' or 'skip'.
    """
    local = action_int - layout.card_reward_start
    # Reference action layout for pick_card vs skip vs special.
    if local == 3:  # skip slot
        return "SKIP card reward"
    if 0 <= local <= 2:
        pick_actions = [a for a in actions if a.get("action") == "pick_card"]
        if local < len(pick_actions):
            card_id_str = pick_actions[local].get("card_id")
            if card_id_str:
                # Convert raw enum name (e.g. "STRIKE_IRONCLAD") to clean label.
                name = card_id_str.title().replace("_", "")
                for suffix in ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent", "Colorless"):
                    if name.endswith(suffix):
                        name = name[: -len(suffix)]
                upgrade = "+" if pick_actions[local].get("upgraded") else ""
                return f"PICK {name}{upgrade}"
            return f"PICK option{local}"
        # might be pick_potion / pick_relic_reward
        if any(a.get("action") == "pick_potion" for a in actions) and local == 0:
            potion_action = next(a for a in actions if a.get("action") == "pick_potion")
            pid = potion_action.get("potion_id") or potion_action.get("potion") or "?"
            return f"PICK potion {pid}"
        if any(a.get("action") == "pick_relic_reward" for a in actions) and local == 0:
            relic_action = next(a for a in actions if a.get("action") == "pick_relic_reward")
            rid = relic_action.get("relic_id") or "?"
            return f"PICK relic {rid}"
        return f"option{local}"
    if action_int == layout.card_reward_reroll:
        return "REROLL card reward"
    if layout.card_reward_extra_start <= action_int < layout.card_reward_extra_start + layout.card_reward_extra_size:
        return f"PICK extra option {action_int - layout.card_reward_extra_start + 3}"
    # Fallback: show available actions so the user can see what was offered
    # (helps diagnose phases where the action int doesn't decode cleanly --
    # e.g. relic-followup rewards that produce many sequential picks).
    types = sorted({str(a.get("action", "?")) for a in actions})
    return f"card_reward action {action_int} (offered types: {','.join(types)})"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=str)
    parser.add_argument("--character-id", type=str, default="Ironclad")
    parser.add_argument("--ascension-level", type=int, default=0)
    parser.add_argument("--max-acts", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--reward-shaping", action="store_true")
    parser.add_argument("--boss-practice-mode", action="store_true")
    parser.add_argument("--include-deck-features", action="store_true")
    parser.add_argument("--include-deck-upgrade-counts", action="store_true")
    parser.add_argument("--include-map-options", action="store_true")
    parser.add_argument("--include-enemy-rich-features", action="store_true")
    parser.add_argument("--include-pile-contents", action="store_true")
    parser.add_argument("--include-map-lookahead", action="store_true")
    parser.add_argument("--include-future-intents", action="store_true")
    parser.add_argument("--disable-neow", action="store_true")
    parser.add_argument("--end-on-act-clear", action="store_true",
                        help="Match the training env: terminate as WIN on boss kill. "
                             "Required when narrating a model trained with this flag "
                             "(otherwise the episode keeps running past the boss into "
                             "BOSS_RELIC and times out as LOSS even though the boss died).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args(argv)

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Model not found: {model_path}", file=sys.stderr)
        return 1

    try:
        from sb3_contrib import MaskablePPO
        from sb3_contrib.common.wrappers import ActionMasker
    except ImportError:
        print("Requires sb3-contrib.")
        return 1

    from sts2_env.gym_env.run_env import STS2RunEnv, _LAYOUT
    from sts2_env.run.run_manager import RunManager

    base_env = STS2RunEnv(
        character_id=args.character_id,
        ascension_level=args.ascension_level,
        max_steps=args.max_steps,
        max_acts=args.max_acts,
        reward_shaping=args.reward_shaping,
        boss_practice_mode=args.boss_practice_mode,
        include_deck_features=args.include_deck_features,
        include_deck_upgrade_counts=args.include_deck_upgrade_counts,
        include_map_options=args.include_map_options,
        include_enemy_rich_features=args.include_enemy_rich_features,
        include_pile_contents=args.include_pile_contents,
        include_map_lookahead=args.include_map_lookahead,
        include_future_intents=args.include_future_intents,
        end_on_act_clear=args.end_on_act_clear,
        enable_neow=not args.disable_neow,
    )
    env = ActionMasker(base_env, lambda e: e.unwrapped.action_masks())
    model = MaskablePPO.load(str(model_path), env=env)

    obs, info = env.reset(seed=args.seed)
    mgr = base_env._mgr
    total_reward = 0.0
    step = 0
    # Track which cards were played across the run (id -> count).
    card_play_counts: dict[str, int] = {}

    print(f"{'='*72}")
    print(f"NARRATE  model={model_path.name}  seed={args.seed}")
    print(f"  character={args.character_id}  max_acts={args.max_acts}  "
          f"shaping={args.reward_shaping}  deck={args.include_deck_features}")
    print(f"{'='*72}\n")

    last_phase = None
    last_floor = -1
    in_combat = False
    last_pending_choice_id = None  # tracks combat.pending_choice across steps
    turn_no = 0
    in_choose_flow = False
    combat_label = None

    def _snapshot_combat(combat):
        if combat is None:
            return None
        return {
            "player_hp": combat.player.current_hp,
            "player_block": combat.player.block,
            "enemies": [
                {
                    "id": e.combat_id,
                    "name": e.monster_id,
                    "alive": e.is_alive,
                    "hp": e.current_hp,
                    "block": e.block,
                }
                for e in combat.enemies
            ],
            # Snapshot exhaust pile so card-play diffs show what got exhausted
            # this step (Cinder draw-pile-exhaust, hand-exhaust effects, etc.).
            "exhaust_ids": [_clean_card_name(c.card_id) + ("+" if c.upgraded else "")
                            for c in combat.exhaust_pile],
        }

    def _diff_enemies(before, after):
        """Return short list of enemy events between two combat snapshots."""
        if before is None or after is None:
            return []
        events = []
        before_by_id = {e["id"]: e for e in before["enemies"]}
        for ea in after["enemies"]:
            eb = before_by_id.get(ea["id"])
            if eb is None:
                events.append(f"{ea['name']} appeared (HP {ea['hp']}/{ea['hp']})")
                continue
            if eb["alive"] and not ea["alive"]:
                events.append(f"{ea['name']} defeated")
            elif ea["hp"] != eb["hp"]:
                events.append(f"{ea['name']} HP {eb['hp']} -> {ea['hp']}")
        return events

    while True:
        masks = env.action_masks()
        action_arr, _ = model.predict(
            obs, action_masks=masks, deterministic=not args.stochastic,
        )
        action = int(action_arr)
        phase = mgr.phase if mgr is not None else "?"
        floor = info.get("floor", 0)

        # ---- emit phase/floor header on transition ----
        if floor != last_floor:
            rs = mgr.run_state
            potions_held = [
                getattr(p, "potion_id", "?") for p in rs.player.potions if p is not None
            ]
            potions_str = (
                f"  |  Potions [{', '.join(potions_held)}]" if potions_held else "  |  Potions []"
            )
            relics_str = (
                f"  |  Relics {len(rs.player.relics)}"
            )
            print(f"\n{'='*72}")
            print(f"FLOOR {floor}  |  HP {rs.player.current_hp}/{rs.player.max_hp}  "
                  f"|  Gold {rs.player.gold}  |  Deck {len(rs.player.deck)} cards"
                  f"{relics_str}{potions_str}")
            print(f"{'='*72}")
            last_floor = floor

        just_entered_phase = phase != last_phase
        if just_entered_phase:
            print(f"\n-- phase: {phase} --")
            if phase == RunManager.PHASE_COMBAT:
                combat = mgr.get_combat_state()
                if combat is not None and combat.enemies:
                    label = " + ".join(
                        e.monster_id for e in combat.enemies if e.is_alive
                    )
                    combat_label = label
                    print(f"   ENCOUNTER: {label}")
                    for e in combat.enemies:
                        if e.is_alive:
                            print(f"     - {_fmt_creature(e)}  intent: {_fmt_intent(combat, e)}")
                in_combat = True
                turn_no = 0
            else:
                if in_combat:
                    in_combat = False
            last_phase = phase

        # ---- choose/confirm_choice sub-flow ----
        # Some relics (e.g. ASTROLABE: "pick 3 colorless rares") and events
        # produce a multi-card selection UI that reuses combat-area slots
        # regardless of the underlying phase. Detect that first so the action
        # int decodes into a real card name instead of "card_reward action 21".
        choose_actions = mgr.get_available_actions() if mgr is not None else []
        is_choose_flow = any(
            a.get("action") in {"choose", "confirm_choice"} for a in choose_actions
        )
        if is_choose_flow and phase != RunManager.PHASE_COMBAT:
            local = action - _LAYOUT.combat_start
            picked = [a for a in choose_actions if a.get("action") == "choose"]
            # Print the prompt + offered options the first time we see this UI.
            if not in_choose_flow:
                prompt = next(
                    (a.get("prompt") for a in choose_actions if a.get("prompt")),
                    None,
                )
                selected_count = next(
                    (a.get("selected_count") for a in choose_actions
                     if a.get("action") == "confirm_choice"),
                    0,
                )
                if prompt:
                    print(f"  CHOICE prompt: {prompt!r}  (selected so far: {selected_count})")
                offered = [
                    f"{a.get('card_id', '?')}{' [SEL]' if a.get('selected') else ''}"
                    for a in picked
                ]
                if offered:
                    print(f"  CHOICE options ({len(offered)}): {offered}")
                in_choose_flow = True
            if local == 0:
                print(f"    -> CONFIRM choice (selected {next((a.get('selected_count') for a in choose_actions if a.get('action') == 'confirm_choice'), '?')})")
                in_choose_flow = False
            else:
                idx = local - 1
                if 0 <= idx < len(picked):
                    cid = picked[idx].get("card_id", "?")
                    pile = picked[idx].get("source_pile", "")
                    sel = picked[idx].get("selected", False)
                    arrow = "DESELECT" if sel else "SELECT"
                    print(f"    -> {arrow} {cid}" + (f" (from {pile})" if pile else ""))
                else:
                    print(f"    -> choose action local#{local} (out of range)")
            # Fall through to the regular phase block? No -- the choose flow
            # consumed this step. Skip the rest of the phase handlers below.
            obs, reward, term, trunc, info = env.step(action)
            last_phase = phase
            if term or trunc:
                break
            continue

        # ---- per-step description ----
        if phase == RunManager.PHASE_COMBAT:
            combat = mgr.get_combat_state()
            if combat is not None:
                # Surface in-combat card-choice options (e.g. SkillPotion /
                # AttackPotion / PowerPotion generate 3 random cards, the
                # player picks one). Print the option list the first time
                # we see a new pending_choice so the user can evaluate the
                # bot's pick relative to what was actually offered.
                cur_choice = combat.pending_choice
                cur_choice_id = id(cur_choice) if cur_choice is not None else None
                if cur_choice is not None and cur_choice_id != last_pending_choice_id:
                    prompt = cur_choice.prompt or "<no prompt>"
                    opt_names = []
                    for opt in cur_choice.options:
                        cname = _clean_card_name(opt.card.card_id)
                        if opt.card.upgraded:
                            cname += "+"
                        opt_names.append(cname)
                    print(f"    CHOICE prompt: {prompt!r}")
                    if opt_names:
                        print(f"    CHOICE options ({len(opt_names)}): [{', '.join(opt_names)}]")
                last_pending_choice_id = cur_choice_id
                # New turn header when turn_count changes
                if combat.turn_count != turn_no:
                    turn_no = combat.turn_count
                    hand_str = ", ".join(_fmt_card(c) for c in combat.hand)
                    # Player negative powers (Entangled, Weak, Frail, NoDraw, ...)
                    # often explain why a turn does very little; surface them in
                    # the header instead of hiding them in the obs encoding.
                    p_powers = getattr(combat.player, "powers", None) or {}
                    p_power_parts = []
                    for pid, p in p_powers.items():
                        nm = getattr(pid, "name", str(pid))
                        amt = getattr(p, "amount", None)
                        if nm in ("STRENGTH", "DEXTERITY"):
                            # already in standard player stat lines if non-zero
                            if amt:
                                p_power_parts.append(f"{nm}={amt}")
                        elif amt and amt != 0:
                            p_power_parts.append(f"{nm}{('=' + str(amt)) if amt != 1 else ''}")
                    p_power_str = (" | " + ",".join(p_power_parts)) if p_power_parts else ""
                    print(f"\n  Turn {turn_no} | E {combat.energy}/{combat.max_energy} | "
                          f"HP {combat.player.current_hp}/{combat.player.max_hp} | "
                          f"blk {combat.player.block}{p_power_str}")
                    print(f"  Hand: [{hand_str}]")
                    # Show what each live enemy is planning this turn,
                    # plus the next few turns' intent types if --include-future-intents.
                    # The future-intent block is read straight from the agent's obs
                    # slice so what we print matches what the policy actually sees
                    # -- not a separate walk that might disagree (the encoder
                    # already resolves RandomBranchState into a per-slot union).
                    future_slice = None
                    if args.include_future_intents:
                        from sts2_env.gym_env.run_env import OBS_KEY_FUTURE_INTENTS
                        raw = obs.get(OBS_KEY_FUTURE_INTENTS) if isinstance(obs, dict) else None
                        if raw is not None:
                            future_slice = np.asarray(raw)
                    _intent_short = {
                        IntentType.ATTACK: "ATK", IntentType.MULTI_ATTACK: "MAT",
                        IntentType.DEFEND: "DEF", IntentType.BUFF: "BUF",
                        IntentType.DEBUFF: "DEB",
                    }
                    for ei, e in enumerate(combat.enemies):
                        if not e.is_alive:
                            continue
                        intent = _fmt_intent(combat, e)
                        future_str = ""
                        if future_slice is not None and ei < future_slice.shape[0]:
                            slots = []
                            for t in range(future_slice.shape[1]):
                                bits = future_slice[ei, t]
                                names = [
                                    _intent_short[it]
                                    for j, it in enumerate(INTENT_TYPES)
                                    if bits[j] > 0.5
                                ]
                                slots.append("+".join(names) if names else "---")
                            future_str = f"  next: [{' | '.join(slots)}]"
                        print(f"    Enemy: {_fmt_creature(e)}  intent: {intent}{future_str}")
                kind, text = _describe_combat_action(combat, action, _LAYOUT)
                marker = "    -> " if kind == "play" else "    .. " if kind == "end_turn" else "    -> "
                print(f"{marker}{text}")
                # Diagnostic: an "idle" end-turn (didn't play anything) with energy
                # still in the pool and playable actions in the mask is the kind of
                # thing that hints at a bug (mask wrong, power blocked all plays,
                # or just-under-trained policy). Surface it -- but only when the
                # decision actually looks suspect: skipping defends with 0 incoming
                # damage is fine, skipping attacks against killable enemies is not.
                if kind == "end_turn" and combat.energy > 0:
                    combat_mask = masks[
                        _LAYOUT.combat_start: _LAYOUT.combat_start + _LAYOUT.combat_size
                    ]
                    n_play_options = int((combat_mask[1:] > 0).sum())
                    if n_play_options > 0:
                        # Count playable cards (cost <= energy, not unplayable).
                        playable = sum(
                            1 for c in combat.hand
                            if getattr(c, "cost", 99) <= combat.energy
                            and not getattr(c, "unplayable", False)
                        )
                        # Filter: only flag end-turns that look genuinely wasteful.
                        # 1) incoming dmg > 0 and we have unused Defends, OR
                        # 2) there's a killable enemy and we have an attack we could
                        #    play (max single-card damage in hand >= some enemy HP).
                        incoming_dmg = 0
                        try:
                            for e in combat.alive_enemies:
                                ai = combat.enemy_ais.get(e.combat_id)
                                if ai is None:
                                    continue
                                for it in ai.current_move.intents:
                                    if it.intent_type in (IntentType.ATTACK, IntentType.MULTI_ATTACK):
                                        incoming_dmg += it.damage * max(1, it.hits)
                        except Exception:
                            pass
                        unblocked_incoming = max(0, incoming_dmg - combat.player.block)
                        has_unused_defend = any(
                            (getattr(c, "base_block", None) or 0) > 0
                            and getattr(c, "cost", 99) <= combat.energy
                            for c in combat.hand
                        )
                        has_killable_attack = False
                        try:
                            for c in combat.hand:
                                if getattr(c, "base_damage", None) is None:
                                    continue
                                if getattr(c, "cost", 99) > combat.energy:
                                    continue
                                hits = int(c.effect_vars.get("repeat", 1) or 1)
                                total_dmg = c.base_damage * hits
                                for e in combat.alive_enemies:
                                    if total_dmg >= e.current_hp:
                                        has_killable_attack = True
                                        break
                                if has_killable_attack:
                                    break
                        except Exception:
                            pass
                        suspicious = (
                            (unblocked_incoming > 0 and has_unused_defend)
                            or has_killable_attack
                        )
                        if suspicious:
                            print(
                                f"       [idle end-turn: E={combat.energy}, "
                                f"{n_play_options} play actions unmasked, "
                                f"{playable} cost<=E playable cards in hand, "
                                f"incoming={unblocked_incoming}, "
                                f"killable={has_killable_attack}]"
                            )
                # Track card-play usage for the run-end summary.
                if kind == "play":
                    from sts2_env.gym_env.action_space import action_to_card_and_target
                    local = action - _LAYOUT.combat_start
                    hand_idx, _ = action_to_card_and_target(local)
                    if hand_idx is not None and hand_idx < len(combat.hand):
                        cid = _clean_card_name(combat.hand[hand_idx].card_id)
                        if combat.hand[hand_idx].upgraded:
                            cid += "+"
                        card_play_counts[cid] = card_play_counts.get(cid, 0) + 1
        elif phase == RunManager.PHASE_CARD_REWARD:
            actions = mgr.get_available_actions()
            # Label the *kind* of card-reward phase the run is in. Without this,
            # follow-up rewards from relics like War Paint (UpgradeCardsReward)
            # look like normal card picks but actually upgrade existing deck
            # cards instead of adding new ones.
            cur_rew = getattr(mgr, "_current_reward", None)
            if cur_rew is not None and last_phase != phase:
                rtype = type(cur_rew).__name__
                if rtype != "CardReward":
                    print(f"  (reward kind: {rtype})")
            text = _describe_card_reward_action(actions, action, _LAYOUT)
            opts = []
            for a in actions:
                if a.get("action") != "pick_card":
                    continue
                cid = a.get("card_id", "?")
                # Strip color suffixes for readability
                name = cid.title().replace("_", "")
                for suffix in ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent", "Colorless"):
                    if name.endswith(suffix):
                        name = name[: -len(suffix)]
                upgrade = "+" if a.get("upgraded") else ""
                opts.append(f"{name}{upgrade}")
            potions_offered = [
                a.get("potion_id", "?") for a in actions if a.get("action") == "pick_potion"
            ]
            relics_offered = [
                a.get("relic_id", "?") for a in actions if a.get("action") == "pick_relic_reward"
            ]
            if opts:
                print(f"  card options: [{', '.join(opts)}]")
            if potions_offered:
                print(f"  potion offered: {potions_offered[0]}")
            if relics_offered:
                rid = relics_offered[0]
                desc = _relic_description(rid)
                if desc:
                    print(f"  relic offered: {rid} ({desc})")
                else:
                    print(f"  relic offered: {rid}")
            print(f"  -> {text}")
        elif phase == RunManager.PHASE_MAP_CHOICE:
            local = action - _LAYOUT.map_start
            actions_avail = mgr.get_available_actions()
            if 0 <= local < len(actions_avail):
                a = actions_avail[local]
                node_type = a.get("point_type", "?")
                coord = a.get("coord", ("?", "?"))
                print(f"  -> choose map node #{local}: {node_type} at {coord}")
            else:
                print(f"  -> choose map node #{local}")
        elif phase == RunManager.PHASE_BOSS_RELIC:
            local = action - _LAYOUT.boss_relic_start
            actions = mgr.get_available_actions()
            pick_actions = [a for a in actions if a.get("action") == "pick_relic"]
            # Show the full list of offered boss relics on the first action,
            # then identify which one was chosen.
            if just_entered_phase:
                offered = [a.get("relic_id", "?") for a in pick_actions]
                print(f"  boss relic options: {offered}")
            chosen_id = pick_actions[local].get("relic_id", "?") if 0 <= local < len(pick_actions) else f"option#{local}"
            print(f"  -> PICK boss relic {chosen_id}")
        elif phase == RunManager.PHASE_SHOP:
            local = action - _LAYOUT.shop_start
            if local == 0:
                print(f"  -> leave shop")
            else:
                # Resolve which item was bought by inspecting the manager's
                # ordered buyable list at the time of the action.
                actions = mgr.get_available_actions()
                buyable = [a for a in actions if a.get("action") != "leave_shop"]
                idx = local - 1
                if 0 <= idx < len(buyable):
                    a = buyable[idx]
                    if a.get("action") == "buy_card":
                        label = f"card {a.get('card_id', '?')}"
                    elif a.get("action") == "buy_relic":
                        label = f"relic {a.get('relic_id', '?')}"
                    elif a.get("action") == "buy_potion":
                        # buy_potion exposes index + rarity but not potion_id
                        # via mgr.get_available_actions; we look it up in the
                        # shop inventory directly so the buyer sees what they
                        # actually got.
                        pname = "?"
                        inv = getattr(mgr, "_shop_inventory", None)
                        idx = a.get("index")
                        if inv is not None and idx is not None:
                            try:
                                pname = inv.potions[idx].potion_id
                            except (AttributeError, IndexError):
                                pname = f"slot{idx}"
                        rarity = a.get("rarity", "")
                        label = f"potion {pname} ({rarity})" if rarity else f"potion {pname}"
                    elif a.get("action") == "remove_card":
                        label = "remove card from deck"
                    else:
                        label = str(a)
                    cost = a.get("price") or a.get("cost") or a.get("gold_cost")
                    on_sale = a.get("on_sale", False)
                    sale_str = " [SALE]" if on_sale else ""
                    cost_str = f" ({cost}g{sale_str})" if cost is not None else ""
                    print(f"  -> BUY {label}{cost_str}")
                else:
                    print(f"  -> shop action #{local} (out of range, leaving)")
        elif phase == RunManager.PHASE_REST_SITE:
            local = action - _LAYOUT.rest_start
            print(f"  -> rest option #{local}")
        elif phase == RunManager.PHASE_EVENT:
            local = action - _LAYOUT.event_start
            event_name = (
                getattr(getattr(mgr, "_event_model", None), "event_id", None)
                or "?"
            )
            actions_avail = [
                a for a in mgr.get_available_actions()
                if a.get("action") == "event_choice"
            ]
            # Surface all available options first so the reader can see the
            # decision context (especially Neow's positive/positive/cursed
            # trio). For each option include category tag and any visible
            # reward hint from the label.
            if just_entered_phase:
                for i, a in enumerate(actions_avail):
                    label = a.get("label", a.get("option_id", "?"))
                    oid = a.get("option_id", "")
                    tag = _event_option_category(oid)
                    tag_str = f"[{tag}] " if tag else ""
                    print(f"  option {i}: {tag_str}{label}")
            if 0 <= local < len(actions_avail):
                opt = actions_avail[local]
                label = opt.get("label", opt.get("option_id", "?"))
                tag = _event_option_category(opt.get("option_id", ""))
                tag_str = f"[{tag}] " if tag else ""
                print(f"  -> event {event_name} #{local}: {tag_str}{label}")
            else:
                print(f"  -> event {event_name} option #{local}")
        elif phase == RunManager.PHASE_TREASURE:
            print(f"  -> collect treasure")
        else:
            print(f"  -> action {action} (phase={phase})")

        # Snapshot player state before stepping any event-like phase so we can
        # report the actual delta (HP+9 from SapphireSeed Eat, Gold-50 from
        # buying, deck+1 from a card-add event, etc.) without the user having
        # to diff the next Floor header by eye.
        _event_pre = None
        _deck_card_ids_before = None
        _relic_ids_before = None
        if phase in (RunManager.PHASE_EVENT, RunManager.PHASE_TREASURE, RunManager.PHASE_CARD_REWARD):
            _event_pre = (
                mgr.run_state.player.current_hp,
                mgr.run_state.player.max_hp,
                mgr.run_state.player.gold,
                len(mgr.run_state.player.deck),
                len(mgr.run_state.player.relics),
                sum(1 for p in mgr.run_state.player.potions if p is not None),
            )
            # Track exact deck/relic membership so we can surface which cards
            # were added by event-effect / relic-on-obtain rewards (e.g.
            # Arcane Scroll adds a random Rare card -- the user wants to know
            # *which* card landed in the deck).
            _deck_card_ids_before = [_clean_card_name(c.card_id) + ("+" if c.upgraded else "") for c in mgr.run_state.player.deck]
            _relic_ids_before = list(mgr.run_state.player.relics)

        # Snapshot combat state before stepping so we can describe what the
        # enemies did during the env-step (most visible right after END TURN).
        combat_before = _snapshot_combat(mgr.get_combat_state()) if phase == RunManager.PHASE_COMBAT else None

        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward
        step += 1

        # Event effect diff: surface the actual effect of the chosen event
        # option (HP+9 from SapphireSeed Eat, Gold-50 from a buying event, etc.)
        # instead of leaving the user to read the next floor's header.
        if _event_pre is not None and mgr is not None:
            rs = mgr.run_state
            post = (
                rs.player.current_hp, rs.player.max_hp, rs.player.gold,
                len(rs.player.deck), len(rs.player.relics),
                sum(1 for p in rs.player.potions if p is not None),
            )
            labels = ("HP", "maxHP", "Gold", "Deck", "Relics", "Potions")
            parts = []
            for label, before_val, after_val in zip(labels, _event_pre, post):
                d = after_val - before_val
                if d != 0:
                    parts.append(f"{label}{'+' if d > 0 else ''}{d}")
            # Diff exact deck membership so we can name the cards added
            # by relic on-obtain effects (e.g. Arcane Scroll adds 1 random Rare).
            added_cards: list[str] = []
            removed_cards: list[str] = []
            if _deck_card_ids_before is not None:
                deck_after = [_clean_card_name(c.card_id) + ("+" if c.upgraded else "") for c in rs.player.deck]
                before_pool = list(_deck_card_ids_before)
                for c in deck_after:
                    if c in before_pool:
                        before_pool.remove(c)
                    else:
                        added_cards.append(c)
                # remaining in before_pool are removed cards
                removed_cards = before_pool
            if added_cards:
                parts.append(f"added cards: {', '.join(added_cards)}")
            if removed_cards:
                parts.append(f"removed cards: {', '.join(removed_cards)}")
            if parts:
                print(f"     << event effect: {', '.join(parts)}")

        # Enemy-turn narration: when the player ended their turn, describe
        # the resulting state changes (player HP delta, enemy block/HP delta).
        if (
            phase == RunManager.PHASE_COMBAT
            and combat_before is not None
            and not (term or trunc)
        ):
            combat_after = _snapshot_combat(mgr.get_combat_state())
            if combat_after is not None:
                hp_delta = combat_after["player_hp"] - combat_before["player_hp"]
                blk_delta = combat_after["player_block"] - combat_before["player_block"]
                enemy_events = _diff_enemies(combat_before, combat_after)
                # Diff exhaust pile to surface cards exhausted this step
                # (Cinder, hand-exhaust effects, exhaust-keyword cards, etc.).
                exhaust_before = list(combat_before.get("exhaust_ids", []))
                exhaust_after = list(combat_after.get("exhaust_ids", []))
                newly_exhausted: list[str] = []
                for name in exhaust_after:
                    if name in exhaust_before:
                        exhaust_before.remove(name)
                    else:
                        newly_exhausted.append(name)
                if hp_delta != 0 or enemy_events or blk_delta != 0 or newly_exhausted:
                    parts = []
                    if hp_delta < 0:
                        parts.append(f"player took {-hp_delta} dmg "
                                     f"(HP {combat_before['player_hp']} -> "
                                     f"{combat_after['player_hp']})")
                    elif hp_delta > 0:
                        parts.append(f"player healed {hp_delta}")
                    if blk_delta > 0 and hp_delta == 0:
                        parts.append(f"blocked all dmg (+{blk_delta} blk)")
                    for ev in enemy_events:
                        parts.append(ev)
                    if newly_exhausted:
                        parts.append(f"exhausted: {', '.join(newly_exhausted)}")
                    if parts:
                        print(f"    << {' | '.join(parts)}")

                # Phase-tagged event log: when END_TURN is processed combat
                # runs through player_before_turn_end -> turn_end_in_hand ->
                # player_after_turn_end (Poison, etc.) -> enemy_turn
                # (FlameBarrier reactions, enemy attacks) -> next
                # player_turn_start (Mercury Hourglass, turn-start powers).
                # Surface what fired in each phase so Poison-vs-Doom-vs-MH
                # interactions are unambiguous.
                phase_events = getattr(combat_after, "phase_events", None) \
                    if hasattr(combat_after, "phase_events") else None
                phase_events = phase_events or (
                    getattr(mgr.get_combat_state(), "last_turn_phase_events", None) or []
                )
                if phase_events:
                    _PHASE_LABEL = {
                        "player_before_turn_end": "before turn end",
                        "player_turn_end_in_hand": "turn-end-in-hand effects",
                        "player_after_turn_end": "after turn end (poison etc.)",
                        "enemy_turn": "enemy turn",
                        "player_turn_start": "next turn start",
                    }
                    grouped: dict[str, list[dict]] = {}
                    for ev in phase_events:
                        grouped.setdefault(ev.get("phase", "?"), []).append(ev)
                    for phase in ("player_before_turn_end",
                                  "player_turn_end_in_hand",
                                  "player_after_turn_end",
                                  "enemy_turn",
                                  "player_turn_start"):
                        evs = grouped.get(phase, [])
                        if not evs:
                            continue
                        label = _PHASE_LABEL.get(phase, phase)
                        # Aggregate damage to/from each creature for readability
                        agg_target: dict[str, int] = {}
                        for ev in evs:
                            t = ev.get("target")
                            name = getattr(t, "monster_id", None) \
                                or ("player" if getattr(t, "is_player", False) else "?")
                            agg_target[name] = agg_target.get(name, 0) + 1
                        bits = ", ".join(f"{n}x{c}" for n, c in agg_target.items())
                        print(f"       [phase: {label}]  hits: {bits}")

        if term or trunc:
            break

    won = mgr.player_won if mgr is not None else False
    final_floor = mgr.run_state.total_floor if mgr is not None and mgr.run_state else 0

    from sts2_env.gym_env.run_env import (
        REWARD_WIN, REWARD_DEATH, REWARD_TIMEOUT,
        SHAPING_FLOOR_BONUS, SHAPING_COMBAT_WIN_BONUS,
        SHAPING_ACT_CLEAR_BONUS, SHAPING_ENEMY_DAMAGE_WEIGHT,
    )
    is_truncated = bool(info.get("truncated_by_max_steps", False))
    if won:
        terminal_label, terminal_val = "REWARD_WIN", REWARD_WIN
    elif is_truncated:
        terminal_label, terminal_val = "REWARD_TIMEOUT", REWARD_TIMEOUT
    else:
        terminal_label, terminal_val = "REWARD_DEATH", REWARD_DEATH

    # Inferred shaping breakdown (env doesn't expose per-source totals, so
    # we approximate from the visible state and let the remainder land in
    # enemy_damage shaping).
    floor_bonus = SHAPING_FLOOR_BONUS * final_floor if args.reward_shaping else 0.0
    # Combat wins inferred as floors that hosted real combat -- approximate
    # as final_floor for normal Act 1 (rest/shop/event floors don't grant
    # combat-win, so this is an upper bound).
    combat_win_bonus_max = SHAPING_COMBAT_WIN_BONUS * final_floor if args.reward_shaping else 0.0
    act_clear_bonus = 0.0  # max_acts=1 wins terminate before this fires
    accounted = terminal_val + floor_bonus + combat_win_bonus_max + act_clear_bonus
    enemy_damage_residual = total_reward - accounted

    print(f"\n{'='*72}")
    print(f"EPISODE END  |  {'WIN!' if won else 'LOSS'}  |  "
          f"total_reward {total_reward:+.3f}  |  steps {step}  |  final_floor {final_floor}")
    print(f"{'='*72}")
    if args.reward_shaping:
        print(f"Reward breakdown (approximate):")
        print(f"  {terminal_label:18s}  {terminal_val:+.3f}")
        print(f"  floor_bonus ({final_floor:2d}f x{SHAPING_FLOOR_BONUS})  {floor_bonus:+.3f}")
        print(f"  combat_win (<={final_floor}x{SHAPING_COMBAT_WIN_BONUS})    "
              f"{combat_win_bonus_max:+.3f}  (upper bound)")
        print(f"  enemy_damage residual  {enemy_damage_residual:+.3f}  "
              f"(unaccounted -- mostly SHAPING_ENEMY_DAMAGE_WEIGHT={SHAPING_ENEMY_DAMAGE_WEIGHT}/hp)")
        print(f"  {'='*40}")
        print(f"  total                  {total_reward:+.3f}")
    else:
        print(f"  {terminal_label}: {terminal_val:+.3f}  (no shaping)")
    print(f"{'='*72}")

    # Final inventory: relics, deck, card-play stats
    if mgr is not None and mgr.run_state is not None:
        rs = mgr.run_state
        print(f"\nFinal relics ({len(rs.relics)}):")
        for r in rs.relics:
            rid = getattr(r, "relic_id", None) or getattr(r, "id", None) or str(r)
            print(f"  - {rid}")
        deck_counts: dict[str, int] = {}
        for c in rs.player.deck:
            name = _clean_card_name(c.card_id)
            if c.upgraded:
                name += "+"
            deck_counts[name] = deck_counts.get(name, 0) + 1
        print(f"\nFinal deck ({len(rs.player.deck)} cards):")
        for name, count in sorted(deck_counts.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {count:2d}x {name}")
        print(f"\nCard plays during run (sorted by frequency):")
        for name, count in sorted(card_play_counts.items(), key=lambda x: -x[1]):
            print(f"  {count:3d}  {name}")
        print(f"{'='*72}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
