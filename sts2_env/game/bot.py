"""Heuristic bot for STS2GameEnv: the scoring rules of sts2_env/heuristic_bot.py,
computed from the engine's decision JSON instead of simulator internals.

The bot reads only the env's current decision JSON and ``action_masks()`` and
always returns an index the mask allows; ties go to the lowest index, as in
the simulator bot.  No lookahead.  Rules that could not be ported, and where
the JSON makes a rule read differently, are listed in docs/GAME_BACKEND.md.

    bot = GameHeuristicBot()
    obs, info = env.reset(seed=0)
    while not done:
        obs, r, term, trunc, info = env.step(bot.select(env))
"""

from __future__ import annotations

import numpy as np

from sts2_env.core.enums import CardId
from sts2_env.game import observation as gobs
from sts2_env.game.env import L, legal_actions
from sts2_env.heuristic_bot import _SELF_DAMAGE_CARDS, _STRONG_CARDS as _STRONG, HeuristicBot

# Offered-card value (Ironclad-centric, as in the simulator bot); pure in (card name, deck size).
_card_pick_value = HeuristicBot()._card_pick_value

_UNPLAYABLE = {"SLIMED", "BURN", "DAZED", "WOUND", "VOID", "SHAME", "REGRET"}
_POWER_PER_TURN = {
    "INFLAME": 4.0, "DEMON_FORM_CARD": 4.0, "JUGGERNAUT_CARD": 5.0, "BARRICADE_CARD": 4.0,
    "FEEL_NO_PAIN_CARD": 3.0, "DARK_EMBRACE_CARD": 3.0, "RUPTURE_CARD": 3.0,
}
_POTION_SCORE = {  # potion id -> (with target / several enemies, otherwise); see _potion_score
    "LiquidBronze": 15.0, "StrengthPotion": 14.0, "DexterityPotion": 14.0,
}


def card_name(entry: str | None) -> str:
    """Game card entry (``"CARD.BLUR"`` or ``"BLUR"``) -> our CardId name, else the entry."""
    entry = (entry or "").rpartition(".")[2]
    return next((n for n in (entry, entry + "_CARD", entry + "_STATUS") if n in CardId.__members__), entry)


def _shop_card_name(item: dict) -> str:
    """Shop cards carry only a display name; resolve it through the game's localization."""
    name = item.get("name") or ""
    return card_name(gobs._loc_entries("cards", "title").get(name) or gobs.enum_name(name.replace(" ", "")))


def _hp_ratio(state: dict) -> float:
    p = state.get("player") or {}
    return (p.get("hp") or 0) / max(1, p.get("max_hp") or 0)


def _deck_size(state: dict) -> int:
    p = state.get("player") or {}
    return p.get("deck_size") or len(p.get("deck") or [])


# ---------------------------------------------------------------- combat

def _intent_damage(enemy: dict) -> list[int]:
    """Damage of each attack intent (per-hit x hits), as the game displays it
    (enemy Strength and the player's Vulnerable already applied)."""
    return [
        it.get("total_damage") or (it.get("damage") or 0) * (it.get("hits") or 1)
        for it in enemy.get("intents") or [] if "damage" in it
    ]


def _incoming(enemies: list[dict]) -> int:
    return sum(sum(_intent_damage(e)) for e in enemies)


def _most_threatening(enemies: list[dict]) -> int:
    best, best_dmg = 0, -1
    for j, e in enumerate(enemies):
        for dmg in _intent_damage(e):
            if dmg > best_dmg:
                best, best_dmg = j, dmg
    return best


def _card_play_score(card: dict, j: int, state: dict) -> float:
    """HeuristicBot._card_play_score in HP-equivalent points, from the JSON."""
    enemies = state.get("enemies") or []
    target = enemies[j] if j < len(enemies) else enemies[0]
    p = state.get("player") or {}
    stats = card.get("stats") or {}
    nm = card_name(card.get("id"))
    if nm in _UNPLAYABLE:
        return -1e9
    cost = max(card.get("cost") or 0, 0)
    remaining_turns = max(2, 8 - (state.get("round") or 1))
    hp, hp_ratio = p.get("hp") or 0, _hp_ratio(state)
    score = 0.0

    if card.get("type") == "Attack":
        # Per-target resolved damage (Strength, Weak, the target's Vulnerable).
        row = next((r for r in card.get("damage_by_target") or [] if r.get("target_index") == j), {})
        per_hit = row.get("damage", stats.get("damage"))
        if per_hit is not None:
            hits = int(row.get("repeat") or stats.get("repeat") or 1)
            total = max(0, per_hit - (target.get("block") or 0)) * hits
            score += total
            if total >= (target.get("hp") or 0):
                score += 20.0 + sum(_intent_damage(target)) * 3
            vuln_turns = stats.get("vulnerablepower") or 0
            if vuln_turns > 0:
                score += min(vuln_turns, remaining_turns - 1) * 2 * 8 * 0.5

    block = stats.get("block") or 0
    if block > 0:
        unblocked = max(0, _incoming(enemies) - (p.get("block") or 0))
        score += min(block, unblocked) * 1.5
        if hp_ratio < 0.4 and unblocked >= hp:
            score += 30.0

    if card.get("type") == "Power":
        score += _POWER_PER_TURN.get(nm, 2.0) * remaining_turns

    if nm == "ANGER":
        score += 4.0
    if nm == "BLOODLETTING":
        score += stats.get("energy", 2) * 6.0 - stats.get("hploss", 3)
        if hp_ratio < 0.5:
            score -= 12.0
        if hp_ratio < 0.25:
            return -1e9
    if nm == "HEMOKINESIS":
        score -= 2.0
        if hp_ratio < 0.4:
            score -= 12.0
        if hp_ratio < 0.2:
            return -1e9
    if nm == "OFFERING":
        score += 12 + 6 - 6.0
        if hp_ratio < 0.5:
            score -= 20.0
        if hp_ratio < 0.3:
            return -1e9
    if nm == "NOT_YET":
        missing = (p.get("max_hp") or 0) - hp
        score += min(stats.get("heal", 10), missing) * 1.5
        if missing == 0:
            score -= 10.0

    score -= cost * 2.5
    if cost == 0 and nm not in _SELF_DAMAGE_CARDS:
        score += 3.0
    return score


def _potion_score(state: dict, args: dict) -> float:
    enemies = state.get("enemies") or []
    pot = next((q for q in (state.get("player") or {}).get("potions") or []
                if q.get("index") == args.get("potion_index")), None)
    if pot is None:
        return -1e9
    if not (max((e.get("hp") or 0 for e in enemies), default=0) >= 60 or len(enemies) >= 3):
        return -5.0  # save potions for hard fights
    pid = gobs.potion_id(pot.get("name"))
    targeted = args.get("target_index") is not None
    if pid == "VulnerablePotion":
        return 30.0 if targeted else 10.0
    if pid == "ExplosiveAmpoule":
        return 25.0 if len(enemies) > 1 else 12.0
    if pid == "BloodPotion":
        return 30.0 if _hp_ratio(state) < 0.5 else 8.0
    if pid == "BlockPotion":
        return 20.0 if _incoming(enemies) > 8 else 5.0
    if pid == "FairyInABottle":
        return -1e9
    return _POTION_SCORE.get(pid, 8.0)


def _score_combat(state: dict, a: int, cmd: dict) -> float:
    action, args = cmd["action"], cmd.get("args") or {}
    if action == "end_turn":
        return 0.5
    enemies = state.get("enemies") or []
    if not enemies:
        return -1e9
    if action == "use_potion":
        return _potion_score(state, args)
    hand = state.get("hand") or []
    card = next((c for i, c in enumerate(hand) if c.get("index", i) == args.get("card_index")), None)
    if card is None:
        return -1e9
    j = args.get("target_index")
    return _card_play_score(card, _most_threatening(enemies) if j is None else j, state)


# ------------------------------------------------------------ out of combat

def _score_card_reward(state: dict, a: int, cmd: dict) -> float:
    deck = _deck_size(state)
    if cmd["action"] == "skip_card_reward":
        return 6.0 if deck > 16 else -1.0
    k = cmd["args"]["card_index"]
    if k >= 3:
        return 8.0  # extra reward slots
    return _card_pick_value(card_name((state.get("cards") or [])[k].get("id")), deck)


def _score_map(state: dict, a: int, cmd: dict) -> float:
    args = cmd["args"]
    choice = next((c for c in state.get("choices") or []
                   if c.get("col") == args["col"] and c.get("row") == args["row"]), {})
    node = gobs.enum_name(choice.get("type"))
    hp_ratio = _hp_ratio(state)
    floor = (state.get("context") or {}).get("floor") or 0  # floor within the act
    pre_boss = floor >= 14
    gold = (state.get("player") or {}).get("gold") or 0
    if node == "MONSTER":
        return 1.0 if hp_ratio < 0.35 and not pre_boss else 3.0
    if node == "ELITE":
        if hp_ratio > 0.7 and floor >= 4:
            return 4.5
        return 3.0 if hp_ratio > 0.55 else 0.5
    if node == "REST_SITE":
        if pre_boss:
            return 12.0
        return 8.0 if hp_ratio < 0.5 else 4.0 if hp_ratio < 0.7 else 2.0
    if node == "SHOP":
        return 4.5 if gold >= 200 else 3.0 if gold >= 100 else 1.5
    if node == "TREASURE":
        return 5.5
    if node == "UNKNOWN":
        return 4.0 if hp_ratio >= 0.5 else 2.5
    return 1.0


def _score_rest(state: dict, a: int, cmd: dict) -> float:
    idx = cmd["args"]["option_index"]
    opt = next((o for o in state.get("options") or [] if o.get("index") == idx), {})
    hp_ratio = _hp_ratio(state)
    if opt.get("option_id") == "HEAL":
        return 10.0 if hp_ratio < 0.6 else 5.0
    if opt.get("option_id") == "SMITH":
        return 8.0 if hp_ratio >= 0.6 else 3.0
    return 4.0


def _score_shop(state: dict, a: int, cmd: dict) -> float:
    action, args = cmd["action"], cmd.get("args") or {}
    if action == "leave_room":
        return 0.5
    if action == "buy_relic":
        return 25.0
    if action == "buy_card":
        item = next((c for c in state.get("cards") or [] if c.get("index") == args.get("card_index")), {})
        return 15.0 if _shop_card_name(item) in _STRONG else 5.0
    if action == "buy_potion":
        return 3.0
    if action == "remove_card":
        return 18.0 if _deck_size(state) > 12 else 5.0
    return 0.0


def _score_event(state: dict, a: int, cmd: dict) -> float:
    local = a - L.event_start
    options = state.get("options") or []
    event_id = ((options[0].get("text_key") or "") if options else "").partition(".")[0]
    if event_id == "SAPPHIRE_SEED":
        return 10.0 if local == 0 and _hp_ratio(state) < 0.85 else 4.0
    return max(0.0, 5.0 - local)


_SCORERS = {
    "combat_play": _score_combat,
    "card_reward": _score_card_reward,
    "map_select": _score_map,
    "rest_site": _score_rest,
    "shop": _score_shop,
    "event_choice": _score_event,
}


def _select_order(state: dict) -> list[int] | None:
    """Preferred card order for a card_select at a rest site (upgrade the best
    card) or a shop (remove curses, then the weakest card); None elsewhere."""
    cards = state.get("cards") or []
    room = (state.get("context") or {}).get("room_type")
    value = [_card_pick_value(card_name(c.get("id")), 0) for c in cards]
    if room == "RestSite":
        return sorted(range(len(cards)), key=lambda k: (bool(cards[k].get("upgraded")), -value[k]))
    if room == "Shop":
        return sorted(range(len(cards)), key=lambda k: (cards[k].get("type") not in ("Curse", "Status"), value[k]))
    return None


def _choose_card_select(state: dict, valid: set[int], selected) -> int | None:
    """Toggle preferred cards until min_select is met, then confirm; never
    un-toggles.  Without a preference this is the simulator bot's behaviour
    (lowest valid slot: confirm / skip when allowed, else the first card)."""
    order = _select_order(state)
    multi = int(state.get("max_select") or 1) > 1
    confirm = L.combat_start
    if confirm in valid and (len(selected) >= int(state.get("min_select") or 0) if multi else order is None):
        return confirm
    for k in order if order is not None else range(len(state.get("cards") or [])):
        if k not in selected and confirm + 1 + k in valid:
            return confirm + 1 + k
    return None


def choose_action(state: dict, mask: np.ndarray, selected=frozenset(), skip=frozenset()) -> int:
    """Highest-scoring index allowed by *mask* for this decision JSON.

    *selected* / *skip* are the env's card_select toggles and dead shop
    purchases (see :func:`sts2_env.game.env.legal_actions`).
    """
    valid = [int(a) for a in np.flatnonzero(mask)]
    if not valid:
        return 0
    d = state.get("decision")
    if d == "card_select":
        pick = _choose_card_select(state, set(valid), selected)
        return valid[0] if pick is None else pick
    legal = legal_actions(state, selected, skip)
    scorer = _SCORERS.get(d)
    best, best_s = valid[0], -float("inf")
    for a in valid:
        cmd = legal.get(a)
        s = scorer(state, a, cmd) if scorer is not None and cmd is not None else 0.0
        if s > best_s:
            best, best_s = a, s
    return best


class GameHeuristicBot:
    """``select(env)`` -> action index for an STS2GameEnv (wrappers allowed)."""

    def select(self, env) -> int:
        g = env.unwrapped
        return choose_action(g._state or {}, g.action_masks(), g._selected, g._dead_shop)
