"""Encode sts2-cli decision JSON into the STS2RunEnv observation dict.

The JSON names relics, powers, potions and monsters by their English
display name only, so names are resolved through the game's own
localization tables read at run time from ``$STS2_CLI_DIR/localization_eng``
(nothing of the game is copied into this repository), with a plain
"upper-case the name" fallback when those tables are absent.  A name that
resolves to nothing is counted in :data:`UNMAPPED` and warned about once.

Slots the JSON cannot fill stay zero; docs/GAME_BACKEND.md lists them.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces

from sts2_env.core.constants import MAX_ENEMIES, MAX_HAND_SIZE, MAX_POTION_SLOTS
from sts2_env.core.enums import CardId, CardType, IntentType, PowerId, TargetType
from sts2_env.gym_env import run_env as R
from sts2_env.gym_env.observation import (
    _CARD_ID_TO_IDX,
    _ENEMY_INTENT_SLOT_OFFSETS,
    _ENEMY_POWERS_OFFSET,
    _target_flags,
    EXTRA_ENEMY_POWERS,
    INTENT_BLOCK_SIZE,
    INTENT_TYPES,
    MAX_INTENTS_PER_MOVE,
    NUM_INTENT_TYPES,
    PLAYER_POWERS,
)
from sts2_env.relics.base import RelicId

logger = logging.getLogger(__name__)

#: (kind, display name) -> times seen without a mapping, process-wide.
UNMAPPED: Counter = Counter()

# The JSON does not report potion slot capacity; 3 is the starting capacity.
ASSUMED_POTION_SLOTS = 3


def enum_name(camel: str | None) -> str:
    """``"DebuffStrong"`` -> ``"DEBUFF_STRONG"`` (C# enum text to our enum name)."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", camel or "").upper()


def _key(text: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def _miss(kind: str, name: Any) -> None:
    if (kind, name) not in UNMAPPED:
        logger.warning("game backend: no %s mapping for %r (counted, not encoded)", kind, name)
    UNMAPPED[(kind, name)] += 1


_LOC: dict[str, dict[str, str]] = {}


def _loc_entries(table: str, field: str) -> dict[str, str]:
    """display text -> game entry id for one localization table (empty if unavailable)."""
    if table not in _LOC:
        out: dict[str, str] = {}
        cli = os.environ.get("STS2_CLI_DIR")
        path = Path(cli, "localization_eng", f"{table}.json") if cli else None
        if path is not None and path.is_file():
            for key, text in json.loads(path.read_text(encoding="utf-8")).items():
                entry, _, rest = key.partition(".")
                if rest == field and isinstance(text, str):
                    out.setdefault(text, entry)
        _LOC[table] = out
    return _LOC[table]


_RELICS = {_key(r.name): r.name for r in RelicId}
_POWERS = {_key(p.name): p for p in PowerId}
_POTIONS = {_key(pid): pid for pid in R._get_potion_id_to_idx()}


def _echoed_entry(name: str | None, field: str) -> str | None:
    """The engine prints the raw key (``"FLEX_POTION_POWER.title"``) when a text is missing."""
    suffix = "." + field
    return name[: -len(suffix)] if name and name.endswith(suffix) else None


def _resolve(kind: str, name: str | None, table: dict, loc: str, strip: str = ""):
    entry = _loc_entries(loc, "title").get(name or "") or _echoed_entry(name, "title")
    for cand in (entry.removesuffix(strip) if entry else None, name):
        hit = table.get(_key(cand)) if cand else None
        if hit is not None:
            return hit
    _miss(kind, name)
    return None


def relic_name(name: str | None) -> str | None:
    """Display name -> RelicId member name."""
    return _resolve("relic", name, _RELICS, "relics")


def power_id(name: str | None) -> PowerId | None:
    return _resolve("power", name, _POWERS, "powers", strip="_POWER")


def potion_id(name: str | None) -> str | None:
    """Display name -> our potion id (e.g. ``"AttackPotion"``)."""
    return _resolve("potion", name, _POTIONS, "potions")


def monster_entry(name: str | None) -> str | None:
    """Display name -> game monster entry.  Our simulator has no monster enum
    and the observation has no monster-identity slot, so this only counts
    names it cannot resolve."""
    entry = _loc_entries("monsters", "name").get(name or "") or _echoed_entry(name, "name")
    if entry is None and _loc_entries("monsters", "name"):
        _miss("monster", name)
    return entry


def card_id(game_id: str | None) -> CardId | None:
    """``"CARD.STRIKE_IRONCLAD"`` -> CardId.STRIKE_IRONCLAD.

    Our enum suffixes ``_CARD`` where a card shares its name with a power
    (``CARD.BLUR`` -> CardId.BLUR_CARD), and calls Sloth SLOTH_STATUS."""
    entry = (game_id or "").partition(".")[2]
    cid = next((CardId.__members__[n] for n in (entry, entry + "_CARD", entry + "_STATUS")
                if n in CardId.__members__), None)
    if cid is None:
        _miss("card", game_id)
    return cid


def _powers(items: list | None) -> dict[PowerId, int]:
    out: dict[PowerId, int] = {}
    for p in items or ():
        pid = power_id(p.get("name"))
        if pid is not None:
            out[pid] = out.get(pid, 0) + int(p.get("amount") or 0)
    return out


def _intent(it: dict) -> tuple[IntentType | None, int, int]:
    """(type, per-hit damage, hits).  The game types multi-hit attacks as
    ``Attack`` with ``hits``; the simulator calls them MULTI_ATTACK."""
    hits = int(it.get("hits") or 1)
    itype = IntentType.__members__.get(enum_name(it.get("type")))
    if itype == IntentType.ATTACK and hits > 1:
        itype = IntentType.MULTI_ATTACK
    return itype, int(it.get("damage") or 0), hits


def _write_intent(it: dict, row: np.ndarray, base: int) -> None:
    itype, dmg, hits = _intent(it)
    if itype in INTENT_TYPES:
        row[base + INTENT_TYPES.index(itype)] = 1.0
    row[base + NUM_INTENT_TYPES] = dmg / 30.0
    row[base + NUM_INTENT_TYPES + 1] = hits / 5.0


def _ratio(a: Any, b: Any) -> float:
    return (a or 0) / b if b else 0.0


def _fill_combat(state: dict, obs: dict[str, np.ndarray]) -> None:
    player = state.get("player") or {}
    cs = obs[R.OBS_KEY_COMBAT_SCALAR]
    cs[0] = _ratio(player.get("hp"), player.get("max_hp"))
    cs[1] = (player.get("block") or 0) / 50.0
    cs[2] = (state.get("energy") or 0) / 10.0
    cs[3] = (state.get("max_energy") or 0) / 10.0
    ppow = _powers(state.get("player_powers"))
    for i, pid in enumerate(PLAYER_POWERS):
        cs[4 + i] = ppow.get(pid, 0) / 20.0

    ids, feats = obs[R.OBS_KEY_HAND_CARD_IDS], obs[R.OBS_KEY_HAND_CARD_FEATURES]
    for i, card in enumerate((state.get("hand") or [])[:MAX_HAND_SIZE]):
        cid = card_id(card.get("id"))
        if cid is not None:
            ids[i] = _CARD_ID_TO_IDX[cid] + 1
        stats = card.get("stats") or {}
        kws = set(card.get("keywords") or ())
        f = feats[i]
        f[0] = max(0, card.get("cost") or 0) / 5.0
        f[1] = (stats.get("damage") or 0) / 50.0
        f[2] = (stats.get("block") or 0) / 50.0
        f[3] = 1.0 if card.get("upgraded") else 0.0  # sts2-cli patch adds it; f[12] X-cost: not in the JSON
        ctype = CardType.__members__.get(enum_name(card.get("type")))
        for j, t in enumerate((CardType.ATTACK, CardType.SKILL, CardType.POWER,
                               CardType.STATUS, CardType.CURSE)):
            f[4 + j] = 1.0 if ctype == t else 0.0
        f[9] = 1.0 if "Exhaust" in kws else 0.0
        f[10] = 1.0 if "Ethereal" in kws else 0.0
        f[11] = 1.0 if "Retain" in kws else 0.0
        ttype = TargetType.__members__.get(enum_name(card.get("target_type")))
        if ttype is not None:
            _target_flags(ttype, f, base=13)

    pile = obs[R.OBS_KEY_PILE_SUMMARY]
    pile[0] = (state.get("draw_pile_count") or 0) / 20.0
    pile[1] = (state.get("discard_pile_count") or 0) / 20.0
    # pile[2] exhaust count: not in the JSON.

    ef = obs[R.OBS_KEY_ENEMY_FEATURES]
    rich = obs.get(R.OBS_KEY_ENEMY_RICH_FEATURES)
    # The JSON lists only living enemies; slot i == target_index i.
    for i, enemy in enumerate((state.get("enemies") or [])[:MAX_ENEMIES]):
        monster_entry(enemy.get("name"))
        row = ef[i]
        row[0] = 1.0
        row[1] = _ratio(enemy.get("hp"), enemy.get("max_hp"))
        row[2] = (enemy.get("block") or 0) / 50.0
        intents = (enemy.get("intents") or [])[:MAX_INTENTS_PER_MOVE]
        for k, it in enumerate(intents):
            _write_intent(it, row, _ENEMY_INTENT_SLOT_OFFSETS[k])
        epow = _powers(enemy.get("powers"))
        row[_ENEMY_POWERS_OFFSET] = epow.get(PowerId.VULNERABLE, 0) / 10.0
        row[_ENEMY_POWERS_OFFSET + 1] = epow.get(PowerId.WEAK, 0) / 10.0
        row[_ENEMY_POWERS_OFFSET + 2] = epow.get(PowerId.STRENGTH, 0) / 10.0
        if rich is not None:
            for k, it in enumerate(intents):
                _write_intent(it, rich[i], k * INTENT_BLOCK_SIZE)
            base = MAX_INTENTS_PER_MOVE * INTENT_BLOCK_SIZE
            for j, pid in enumerate(EXTRA_ENEMY_POWERS):
                rich[i, base + j] = epow.get(pid, 0) / 10.0


def _map_type(text: str | None) -> int | None:
    return R._MAP_POINT_TYPE_INDEX.get(enum_name(text))


def _fill_map_lookahead(choices: list, game_map: dict, out: np.ndarray) -> None:
    nodes = {(n["col"], n["row"]): n for row in game_map.get("rows") or [] for n in row}
    boss = game_map.get("boss")
    if boss:
        nodes.setdefault((boss["col"], boss["row"]), boss)
    for slot, choice in enumerate(choices[:R.MAX_MAP_OPTIONS]):
        frontier = [nodes[k] for k in [(choice["col"], choice["row"])] if k in nodes]
        for depth in range(R.MAP_LOOKAHEAD_FLOORS):
            for node in frontier:
                idx = _map_type(node.get("type"))
                if idx is not None:
                    out[slot, depth, idx] = 1.0
            seen: dict = {}
            for node in frontier:
                for ch in node.get("children") or ():
                    k = (ch["col"], ch["row"])
                    if k in nodes:
                        seen.setdefault(k, nodes[k])
            frontier = list(seen.values())
            if not frontier:
                break


def encode_state(
    state: dict,
    space: spaces.Dict,
    *,
    phase: str,
    total_floor: int,
    ascension: int,
    game_map: dict | None = None,
) -> dict[str, np.ndarray]:
    """Return an observation dict matching *space* (keys, shapes, dtypes)."""
    obs = {k: np.zeros(s.shape, dtype=s.dtype) for k, s in space.spaces.items()}
    decision = state.get("decision")
    if decision == "combat_play":
        _fill_combat(state, obs)

    ctx = state.get("context") or {}
    player = state.get("player") or {}
    relics = player.get("relics") or []
    potions = player.get("potions") or []
    deck = player.get("deck") or []

    rs = obs[R.OBS_KEY_RUN_SCALAR]
    rs[0] = ((ctx.get("act") or 1) - 1) / R.OBS_CURRENT_ACT_SCALE
    rs[1] = total_floor / R.OBS_TOTAL_FLOOR_SCALE
    rs[2] = (ctx.get("floor") or 0) / R.OBS_ACT_FLOOR_SCALE
    rs[3] = (player.get("hp") or 0) / max(player.get("max_hp") or 0, 1)
    rs[4] = (player.get("gold") or 0) / R.OBS_GOLD_SCALE
    rs[5] = (player.get("deck_size") or len(deck)) / R.OBS_DECK_SIZE_SCALE
    rs[6] = len(relics) / R.OBS_RELIC_COUNT_SCALE
    rs[7] = len(potions) / ASSUMED_POTION_SLOTS
    rs[8] = ASSUMED_POTION_SLOTS / R.OBS_MAX_POTION_SLOTS_SCALE
    rs[9 + R._PHASE_INDEX.get(phase, 0)] = 1.0
    rs[17] = ascension / R.OBS_ASCENSION_SCALE
    rs[18] = 1.0 if ctx.get("room_type") == "Elite" else 0.0
    rs[19] = 1.0 if ctx.get("room_type") == "Boss" else 0.0

    obs[R.OBS_KEY_RELICS] = R.encode_relics([n for n in map(relic_name, (r.get("name") for r in relics)) if n])
    pot = obs[R.OBS_KEY_POTIONS]
    pot_idx = R._get_potion_id_to_idx()
    for p in potions:
        slot, pid = p.get("index", -1), potion_id(p.get("name"))
        if pid is not None and 0 <= slot < MAX_POTION_SLOTS:
            pot[slot * R.NUM_POTIONS + pot_idx[pid]] = 1.0

    for key, upgraded_only in ((R.OBS_KEY_DECK_COUNTS, False), (R.OBS_KEY_DECK_UPGRADED_COUNTS, True)):
        if key in obs:
            for c in deck:
                cid = card_id(c.get("id"))
                if cid is not None and (c.get("upgraded") or not upgraded_only):
                    obs[key][_CARD_ID_TO_IDX[cid]] += 1.0 / R.DECK_COUNT_NORMALIZER
            np.clip(obs[key], 0.0, 1.0, out=obs[key])

    if decision == "map_select":
        choices = state.get("choices") or []
        if R.OBS_KEY_MAP_OPTIONS in obs:
            for slot, c in enumerate(choices[:R.MAX_MAP_OPTIONS]):
                idx = _map_type(c.get("type"))
                if idx is not None:
                    obs[R.OBS_KEY_MAP_OPTIONS][slot, idx] = 1.0
        if R.OBS_KEY_MAP_LOOKAHEAD in obs and game_map:
            _fill_map_lookahead(choices, game_map, obs[R.OBS_KEY_MAP_LOOKAHEAD])

    for key in (R.OBS_KEY_COMBAT_SCALAR, R.OBS_KEY_HAND_CARD_FEATURES, R.OBS_KEY_PILE_SUMMARY,
                R.OBS_KEY_ENEMY_FEATURES, R.OBS_KEY_RUN_SCALAR):
        np.clip(obs[key], R.OBS_VALUE_LOW, R.OBS_VALUE_HIGH, out=obs[key])
    if R.OBS_KEY_ENEMY_RICH_FEATURES in obs:
        np.clip(obs[R.OBS_KEY_ENEMY_RICH_FEATURES], 0.0, R.OBS_VALUE_HIGH, out=obs[R.OBS_KEY_ENEMY_RICH_FEATURES])
    return obs
