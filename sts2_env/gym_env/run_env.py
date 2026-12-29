"""STS2 Full-Run Gymnasium Environment.

Wraps :class:`RunManager` to expose a complete STS2 run (Acts 0-2) as a
single Gymnasium episode.  Each ``step()`` call corresponds to one player
decision; non-interactive transitions (treasure collection, post-combat
bookkeeping, act transitions) are handled internally by RunManager.

Action space
------------
``Discrete(157)`` with **action masking** so that only the actions valid
for the current game phase are unmasked:

===========  ========  ====================================================
 Slice        Phase     Meaning
===========  ========  ====================================================
 0-114        COMBAT    Card/end-turn/potion actions from combat env
 115-119      MAP       Map choice 0-4
 120-123      CARD_RWD  Card reward pick 0-2, or skip
 124-126      CARD_RWD  Extra card reward picks 3-5 when present
 127-129      BOSS_REL  Boss relic choice 0-2
 130-139      SHOP      Shop action 0-9
 140-144      REST      Rest-site option 0-4
 145-148      EVENT     Event option 0-3
 149          TREASURE  Take and continue
 149          CARD_RWD  Reroll current card reward when available
 150-156      COMBAT    Select acting player 0-6
===========  ========  ====================================================

Observation space
-----------------
Flat ``float32`` vector of size ``RUN_OBS_SIZE``
(131 + 20 + NUM_RELICS + MAX_POTION_SLOTS * NUM_POTIONS).

* Combat observation (131) -- reuses :func:`encode_observation`.
* Run-level scalar state (20):
  - current_act, total_floor, and act_floor normalized by run scales (3)
  - player HP ratio and normalized gold                             (2)
  - normalized deck size and relic count                            (2)
  - num_potions / max_potion_slots (or 0)                        (2)
  - phase one-hot (8 phases)                                     (8)
  - ascension_level / 20                                         (1)
  - is_elite flag, is_boss flag                                  (2)
* Relics multi-hot (NUM_RELICS): one binary dimension per RelicId.
* Potions slot-wise one-hot (MAX_POTION_SLOTS * NUM_POTIONS): each slot
  contributes a NUM_POTIONS one-hot block; empty slots are all zero.

Reward
------
Sparse: **+1** for winning the run, **-1** for death or timeout.

Compatibility
-------------
Implements ``action_masks()`` for *sb3-contrib* ``MaskablePPO``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from sts2_env.cards.reference_static_metadata import warn_if_missing
from sts2_env.core.constants import (
    ACTION_SPACE_SIZE as COMBAT_ACTION_SPACE_SIZE,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
)
from sts2_env.core.enums import RoomType
from sts2_env.gym_env.action_space import (
    action_to_card_and_target,
    action_to_potion_and_target,
    get_action_mask,
    is_potion_action,
)
from sts2_env.gym_env.observation import (
    CARD_ID_VOCAB_SIZE,
    COMBAT_SCALAR_SIZE,
    ENEMY_FEATURES,
    ENEMY_RICH_FEATURES,
    FUTURE_INTENT_LOOKAHEAD,
    HAND_CARD_FEATURES,
    NUM_CARD_IDS,
    NUM_INTENT_TYPES,
    PILE_FEATURES,
    _CARD_ID_TO_IDX as _CARD_ID_TO_INT_IDX,
    encode_combat_scalar,
    encode_enemy_features,
    encode_enemy_rich_features,
    encode_future_intents,
    encode_hand_card_features,
    encode_hand_card_ids,
    encode_pile_contents,
    encode_pile_summary,
)
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.potions.base import PotionInstance
from sts2_env.relics.base import RelicId
from sts2_env.relics.registry import coerce_relic_id, load_all_relics
from sts2_env.run.run_manager import RunManager

# Relic multi-hot encoding: one binary dimension per RelicId enum member.
# Built lazily at first use to avoid forcing relic-module imports at startup.
_RELIC_ID_LIST: list[RelicId] = list(RelicId)
NUM_RELICS: int = len(_RELIC_ID_LIST)
_RELIC_ID_TO_IDX: dict[RelicId, int] = {rid: i for i, rid in enumerate(_RELIC_ID_LIST)}
_RELIC_STRING_TO_IDX: dict[str, int] | None = None


def _get_relic_string_to_idx() -> dict[str, int]:
    """Lazy-build a {stored-string -> index} map covering enum names."""
    global _RELIC_STRING_TO_IDX
    if _RELIC_STRING_TO_IDX is None:
        load_all_relics()
        _RELIC_STRING_TO_IDX = {rid.name: i for rid, i in _RELIC_ID_TO_IDX.items()}
    return _RELIC_STRING_TO_IDX


def encode_relics(relic_strings: list[str]) -> np.ndarray:
    """Encode owned relics as a multi-hot float32 vector of size NUM_RELICS."""
    arr = np.zeros(NUM_RELICS, dtype=np.float32)
    lookup = _get_relic_string_to_idx()
    for s in relic_strings:
        idx = lookup.get(s)
        if idx is None:
            try:
                idx = _RELIC_ID_TO_IDX[coerce_relic_id(s)]
                lookup[s] = idx  # cache for next lookup
            except (KeyError, ValueError):
                continue
        arr[idx] = 1.0
    return arr


# Potion slot-wise one-hot encoding.
# Each of MAX_POTION_SLOTS slots gets a NUM_POTIONS one-hot block; an empty
# slot is all zeros. This preserves which potion sits in which slot so the
# policy can correlate ownership with the slot-indexed action space.
_POTION_ID_TO_IDX: dict[str, int] | None = None
NUM_POTIONS: int = 0


def _get_potion_id_to_idx() -> dict[str, int]:
    """Lazy-build a {potion_id -> index} map, importing all potion models."""
    global _POTION_ID_TO_IDX, NUM_POTIONS
    if _POTION_ID_TO_IDX is None:
        import sts2_env.potions.all  # noqa: F401  - registers all 64 models
        from sts2_env.potions.base import all_potion_models

        ids = sorted(m.potion_id for m in all_potion_models())
        _POTION_ID_TO_IDX = {pid: i for i, pid in enumerate(ids)}
        NUM_POTIONS = len(ids)
    return _POTION_ID_TO_IDX


# Trigger one-time initialization so NUM_POTIONS is set at module load.
_get_potion_id_to_idx()
POTION_OBS_SIZE: int = MAX_POTION_SLOTS * NUM_POTIONS


def encode_potions(potions: list[PotionInstance | None]) -> np.ndarray:
    """Encode held potions as a slot-wise one-hot vector of size POTION_OBS_SIZE.

    Layout: ``arr[slot_idx * NUM_POTIONS + potion_idx] = 1.0`` for each filled
    slot. Empty slots are all zeros.
    """
    arr = np.zeros(POTION_OBS_SIZE, dtype=np.float32)
    lookup = _get_potion_id_to_idx()
    for slot_idx, potion in enumerate(potions[:MAX_POTION_SLOTS]):
        if potion is None:
            continue
        idx = lookup.get(potion.potion_id)
        if idx is None:
            continue
        arr[slot_idx * NUM_POTIONS + idx] = 1.0
    return arr

@dataclass(frozen=True)
class _ActionLayout:
    combat_start: int
    combat_size: int
    map_start: int
    map_size: int
    card_reward_start: int
    card_reward_size: int
    card_reward_extra_start: int
    card_reward_extra_size: int
    boss_relic_start: int
    boss_relic_size: int
    shop_start: int
    shop_size: int
    rest_start: int
    rest_size: int
    event_start: int
    event_size: int
    treasure_start: int
    treasure_size: int
    player_select_start: int
    player_select_size: int

    @property
    def card_reward_reroll(self) -> int:
        return self.treasure_start

    @property
    def total_actions(self) -> int:
        return self.player_select_start + self.player_select_size


def _build_action_layout() -> _ActionLayout:
    combat_start = 0
    combat_size = COMBAT_ACTION_SPACE_SIZE
    map_start = combat_start + combat_size
    map_size = 5
    card_reward_start = map_start + map_size
    card_reward_size = 4
    card_reward_extra_start = card_reward_start + card_reward_size
    card_reward_extra_size = 3
    boss_relic_start = card_reward_extra_start + card_reward_extra_size
    boss_relic_size = 3
    shop_start = boss_relic_start + boss_relic_size
    shop_size = 10
    rest_start = shop_start + shop_size
    rest_size = 5
    event_start = rest_start + rest_size
    event_size = 4
    treasure_start = event_start + event_size
    treasure_size = 1
    player_select_start = treasure_start + treasure_size
    player_select_size = 7
    return _ActionLayout(
        combat_start=combat_start,
        combat_size=combat_size,
        map_start=map_start,
        map_size=map_size,
        card_reward_start=card_reward_start,
        card_reward_size=card_reward_size,
        card_reward_extra_start=card_reward_extra_start,
        card_reward_extra_size=card_reward_extra_size,
        boss_relic_start=boss_relic_start,
        boss_relic_size=boss_relic_size,
        shop_start=shop_start,
        shop_size=shop_size,
        rest_start=rest_start,
        rest_size=rest_size,
        event_start=event_start,
        event_size=event_size,
        treasure_start=treasure_start,
        treasure_size=treasure_size,
        player_select_start=player_select_start,
        player_select_size=player_select_size,
    )


# ---------------------------------------------------------------------------
# Unified action-space layout
# ---------------------------------------------------------------------------

_LAYOUT = _build_action_layout()
TOTAL_ACTIONS = _LAYOUT.total_actions

# Export the legacy names that tests and callers already import.
_COMBAT_START = _LAYOUT.combat_start
_COMBAT_SIZE = _LAYOUT.combat_size
_MAP_START = _LAYOUT.map_start
_MAP_SIZE = _LAYOUT.map_size
_CARD_RWD_START = _LAYOUT.card_reward_start
_CARD_RWD_SIZE = _LAYOUT.card_reward_size
_CARD_RWD_EXTRA_START = _LAYOUT.card_reward_extra_start
_CARD_RWD_EXTRA_SIZE = _LAYOUT.card_reward_extra_size
_BOSS_RELIC_START = _LAYOUT.boss_relic_start
_BOSS_RELIC_SIZE = _LAYOUT.boss_relic_size
_SHOP_START = _LAYOUT.shop_start
_SHOP_SIZE = _LAYOUT.shop_size
_REST_START = _LAYOUT.rest_start
_REST_SIZE = _LAYOUT.rest_size
_EVENT_START = _LAYOUT.event_start
_EVENT_SIZE = _LAYOUT.event_size
_TREASURE_START = _LAYOUT.treasure_start
_TREASURE_SIZE = _LAYOUT.treasure_size
_CARD_RWD_REROLL = _LAYOUT.card_reward_reroll
_PLAYER_SELECT_START = _LAYOUT.player_select_start
_PLAYER_SELECT_SIZE = _LAYOUT.player_select_size

# ---------------------------------------------------------------------------
# Phase index for one-hot encoding (8 phases)
# ---------------------------------------------------------------------------

_PHASE_INDEX: dict[str, int] = {
    RunManager.PHASE_MAP_CHOICE: 0,
    RunManager.PHASE_COMBAT:     1,
    RunManager.PHASE_CARD_REWARD: 2,
    RunManager.PHASE_BOSS_RELIC:  3,
    RunManager.PHASE_SHOP:        4,
    RunManager.PHASE_REST_SITE:   5,
    RunManager.PHASE_EVENT:       6,
    RunManager.PHASE_TREASURE:    7,
}
NUM_PHASES = len(_PHASE_INDEX)

# ---------------------------------------------------------------------------
# Observation size
# ---------------------------------------------------------------------------

_RUN_SCALAR_STATE_SIZE = 20   # see module docstring (act/floor/hp/gold/...)

# Total flat size if the Dict were concatenated -- kept as a back-compat
# constant for code/tests that still want a single integer.
RUN_OBS_SIZE = (
    COMBAT_SCALAR_SIZE
    + MAX_HAND_SIZE                          # hand_card_ids
    + MAX_HAND_SIZE * HAND_CARD_FEATURES     # hand_card_features
    + PILE_FEATURES
    + MAX_ENEMIES * ENEMY_FEATURES
    + _RUN_SCALAR_STATE_SIZE
    + NUM_RELICS
    + POTION_OBS_SIZE
)

DEFAULT_MAX_STEPS = 10_000
DEFAULT_MAX_COMBAT_TURNS = 200

OBS_VALUE_LOW = -1.0
OBS_VALUE_HIGH = 10.0
OBS_CURRENT_ACT_SCALE = 3.0
OBS_TOTAL_FLOOR_SCALE = 50.0
OBS_ACT_FLOOR_SCALE = 20.0
OBS_GOLD_SCALE = 1000.0
OBS_DECK_SIZE_SCALE = 40.0
OBS_RELIC_COUNT_SCALE = 30.0
OBS_MAX_POTION_SLOTS_SCALE = 5.0
OBS_ASCENSION_SCALE = 20.0

# ---------------------------------------------------------------------------
# Reward constants
# ---------------------------------------------------------------------------

REWARD_WIN = 1.0
REWARD_DEATH = -1.0
# Truncation (max_steps reached without termination) is *distinct* from death:
# it usually indicates the policy got stuck in a no-progress loop rather than
# made a fatal play. Penalize it, but more lightly than dying, so the loss
# signal isn't conflated with "died at boss". This is the dial we use to
# diagnose eval-trap problems -- see WinRateCallback's timeout_rate.
REWARD_TIMEOUT = -0.5

# Reward-shaping defaults. Tuned so that completing Act 1 without winning
# accumulates ~+1.0 in shaping bonuses (still < +2 of "shape + win"), giving
# PPO a smooth gradient from "die early" -> "almost reached boss" -> "won".
# Death keeps its -1.0 floor; shaping just raises near-success rewards.
SHAPING_FLOOR_BONUS = 0.03      # per floor advanced (Act 1 ~16 floors -> max ~0.48)
SHAPING_COMBAT_WIN_BONUS = 0.05 # per combat victory (~10 combats/Act 1 -> ~0.5)
SHAPING_ACT_CLEAR_BONUS = 0.3   # bonus when an act boss is cleared mid-run
# What the HP held is worth (0 = off): weight x max HP / the max HP the run began with x V(HP / max HP),
# V(x) = x + SHAPING_HP_CONCAVITY * x * (1 - x); a step is paid the change. A lost run ends at 0, so every
# lost run is paid the same sum (minus what it began with) and only the step that lost or healed the HP
# hears of it at once: the best policy stays the same, a fight gets a signal of its own. With concavity
# 0.5 a point of HP counts 1.5 times as much near death as the mean and 0.5 times near full HP.
# (STS2RunEnv, the older environment, pays weight x the change of HP / max HP and ignores the concavity.)
SHAPING_HP_DELTA_WEIGHT = 0.0
SHAPING_HP_CONCAVITY = 0.0
# Beating the first of the last act's two bosses (Ascension 10); used by game/env.py only.
SHAPING_FINAL_ACT_BOSS_BONUS = 0.0
# What the deck and the relic bar are worth, used by game/env.py only (0 = off): each upgraded card and each
# relic held counts this much, and a step is paid the change (gaining one pays, losing one takes it back).
# A kick for investments a policy has stopped trying (Smith, elites), to be lowered again once they hold up
# by themselves. Same sizes as AlphaDefect's early Defect runs used next to the same 0.02 per floor
# (upgrade 0.04-0.08, relic 0.05; their later runs have both at 0).
SHAPING_UPGRADE_BONUS = 0.0
SHAPING_RELIC_BONUS = 0.0
# A run's commitment (game/env.py reset option "commit", train_entity --commit-frac): each fight in which a
# committed card is played pays this once per card. One rule for every card, so the policy learns to build
# around whatever card it is given while the win still decides (0 = off).
SHAPING_COMMIT_BONUS = 0.0
# Milestones (floors, act bosses) are paid times this scale during a run; the rest of what the
# run earned is refunded in one lump at a clear, so every cleared run scores the same (game/env.py).
SHAPING_MILESTONE_SCALE = 1.0
# Per-step bonus proportional to enemy HP removed this step. Critical for
# boss-practice mode (no floor/combat-win signal until the boss actually dies)
# so the agent gets a dense gradient toward "do damage". Tuned so a typical
# Act 1 boss kill (~250 HP) contributes ~0.5 over the combat.
SHAPING_ENEMY_DAMAGE_WEIGHT = 0.002

# Heuristic-shaped reward: encode bottled_ai's core combat rule
# ("prefer turns that kill an enemy -- unless we take a lot of damage")
# directly into the reward signal. Off by default; enable via
# ``--heuristic-shaping`` to warm-start a policy with this domain prior.
SHAPING_HEURISTIC_KILL_BONUS = 0.02      # per enemy killed in a low-damage step
SHAPING_HEURISTIC_OVERKILL_PENALTY = 0.0  # currently unused (kept for symmetry)
HEURISTIC_HP_LOSS_FRAC = 0.15            # "low damage" = step took < 15% max HP
SHAPING_HEURISTIC_RISKY_KILL_BONUS = 0.005  # weaker bonus when HP loss exceeded
# Extended heuristics (v8): pre-boss rest + curse pick penalty
SHAPING_HEURISTIC_PREBOSS_REST = 0.05    # bonus for picking REST_SITE option
                                          # when next floor will be the act boss
SHAPING_HEURISTIC_CURSE_PICK_PENALTY = 0.05  # penalty for adding a Curse to deck

# ---------------------------------------------------------------------------
# Dict observation schema
# ---------------------------------------------------------------------------

OBS_KEY_COMBAT_SCALAR = "combat_scalar"
OBS_KEY_HAND_CARD_IDS = "hand_card_ids"
OBS_KEY_HAND_CARD_FEATURES = "hand_card_features"
OBS_KEY_PILE_SUMMARY = "pile_summary"
OBS_KEY_ENEMY_FEATURES = "enemy_features"
OBS_KEY_RUN_SCALAR = "run_scalar"
OBS_KEY_RELICS = "relics"
OBS_KEY_POTIONS = "potions"
# Optional deck-composition vector. When the env is constructed with
# ``include_deck_features=True``, the obs Dict gains a NUM_CARD_IDS-long
# normalized count vector telling the policy how many copies of each card
# are in the player's deck. This is critical for card-pick decisions, which
# are otherwise blind to deck synergies. Off by default for backward
# compatibility with checkpoints that were trained without this slice.
OBS_KEY_DECK_COUNTS = "deck_counts"
OBS_KEY_DECK_UPGRADED_COUNTS = "deck_upgraded_counts"
# Optional richer combat slices (opt-in via flags).
OBS_KEY_ENEMY_RICH_FEATURES = "enemy_rich_features"
OBS_KEY_PILE_CONTENTS = "pile_contents"
# Normalization: typical deck has 1-4 copies of any card; cap at 8 so the
# vector stays within [0, 1].
DECK_COUNT_NORMALIZER = 8.0

# Map look-ahead. During PHASE_MAP_CHOICE the env exposes a fixed-size
# tensor (MAX_MAP_OPTIONS x NUM_MAP_POINT_TYPES) one-hot encoding the
# point-type of each currently reachable next node (the same options the
# action mask exposes). When not in map-choice phase, the slice is zero.
# Adding this lets the policy make HP-aware routing decisions like
# "low HP -> prefer REST_SITE over ELITE".
OBS_KEY_MAP_OPTIONS = "map_options"
MAX_MAP_OPTIONS = 5  # matches _LAYOUT.map_size
_MAP_POINT_TYPE_INDEX: dict[str, int] = {
    "MONSTER": 0,
    "ELITE": 1,
    "BOSS": 2,
    "SHOP": 3,
    "REST_SITE": 4,
    "TREASURE": 5,
    "UNKNOWN": 6,
    "ANCIENT": 7,
}
NUM_MAP_POINT_TYPES = len(_MAP_POINT_TYPE_INDEX)

# Map look-ahead — for each immediate option, encode reachable node types
# at floors d+1, d+2, ..., d+LOOKAHEAD_FLOORS as a multi-hot per depth.
# Captures path ORDER (REST -> ELITE vs ELITE -> REST plays out very
# differently), which the simple branch-summary obs cannot.
OBS_KEY_MAP_LOOKAHEAD = "map_lookahead"
MAP_LOOKAHEAD_FLOORS = 4

# ----- Future-intent (v9) -----
# Per-enemy lookahead of intent types over the next FUTURE_INTENT_LOOKAHEAD
# turns. Encoded as multi-hot so RandomBranch states can flag every possible
# intent. Lets the agent plan ahead for boss patterns like
# "buff -> attack 18 -> attack 18 -> debuff" without learning the whole
# transition table from scratch.
OBS_KEY_FUTURE_INTENTS = "future_intents"


def _build_observation_space(
    include_deck_features: bool = False,
    include_map_options: bool = False,
    include_deck_upgrade_counts: bool = False,
    include_enemy_rich_features: bool = False,
    include_pile_contents: bool = False,
    include_map_lookahead: bool = False,
    include_future_intents: bool = False,
) -> spaces.Dict:
    """Construct the Dict observation space used by STS2RunEnv.

    Parameters
    ----------
    include_deck_features : bool
        When True, add ``OBS_KEY_DECK_COUNTS`` to the schema (a normalized
        per-card count vector over the player's deck). Off by default so
        existing checkpoints stay loadable.
    include_map_options : bool
        When True, add ``OBS_KEY_MAP_OPTIONS`` to the schema (a one-hot
        encoding of next-node types during map choice). Off by default
        for backward compatibility with checkpoints predating this slice.
    include_deck_upgrade_counts : bool
        When True, add ``OBS_KEY_DECK_UPGRADED_COUNTS`` (a normalized
        count of UPGRADED copies of each card in the deck). Critical for
        card-pick reasoning since upgraded copies can play very
        differently (cost change, exhaust removal, damage bump). Off by
        default for backward compatibility.
    """
    schema: dict[str, spaces.Space] = {
        OBS_KEY_COMBAT_SCALAR: spaces.Box(
            low=OBS_VALUE_LOW, high=OBS_VALUE_HIGH,
            shape=(COMBAT_SCALAR_SIZE,), dtype=np.float32,
        ),
        OBS_KEY_HAND_CARD_IDS: spaces.Box(
            low=0, high=CARD_ID_VOCAB_SIZE - 1,
            shape=(MAX_HAND_SIZE,), dtype=np.int64,
        ),
        OBS_KEY_HAND_CARD_FEATURES: spaces.Box(
            low=OBS_VALUE_LOW, high=OBS_VALUE_HIGH,
            shape=(MAX_HAND_SIZE, HAND_CARD_FEATURES), dtype=np.float32,
        ),
        OBS_KEY_PILE_SUMMARY: spaces.Box(
            low=OBS_VALUE_LOW, high=OBS_VALUE_HIGH,
            shape=(PILE_FEATURES,), dtype=np.float32,
        ),
        OBS_KEY_ENEMY_FEATURES: spaces.Box(
            low=OBS_VALUE_LOW, high=OBS_VALUE_HIGH,
            shape=(MAX_ENEMIES, ENEMY_FEATURES), dtype=np.float32,
        ),
        OBS_KEY_RUN_SCALAR: spaces.Box(
            low=OBS_VALUE_LOW, high=OBS_VALUE_HIGH,
            shape=(_RUN_SCALAR_STATE_SIZE,), dtype=np.float32,
        ),
        OBS_KEY_RELICS: spaces.Box(
            low=0.0, high=1.0, shape=(NUM_RELICS,), dtype=np.float32,
        ),
        OBS_KEY_POTIONS: spaces.Box(
            low=0.0, high=1.0, shape=(POTION_OBS_SIZE,), dtype=np.float32,
        ),
    }
    if include_map_options:
        schema[OBS_KEY_MAP_OPTIONS] = spaces.Box(
            low=0.0, high=1.0,
            shape=(MAX_MAP_OPTIONS, NUM_MAP_POINT_TYPES),
            dtype=np.float32,
        )
    if include_deck_features:
        schema[OBS_KEY_DECK_COUNTS] = spaces.Box(
            low=0.0, high=1.0,
            shape=(NUM_CARD_IDS,), dtype=np.float32,
        )
    if include_deck_upgrade_counts:
        schema[OBS_KEY_DECK_UPGRADED_COUNTS] = spaces.Box(
            low=0.0, high=1.0,
            shape=(NUM_CARD_IDS,), dtype=np.float32,
        )
    if include_enemy_rich_features:
        schema[OBS_KEY_ENEMY_RICH_FEATURES] = spaces.Box(
            low=0.0, high=OBS_VALUE_HIGH,
            shape=(MAX_ENEMIES, ENEMY_RICH_FEATURES), dtype=np.float32,
        )
    if include_pile_contents:
        schema[OBS_KEY_PILE_CONTENTS] = spaces.Box(
            low=0.0, high=1.0,
            shape=(3, NUM_CARD_IDS), dtype=np.float32,
        )
    if include_map_lookahead:
        schema[OBS_KEY_MAP_LOOKAHEAD] = spaces.Box(
            low=0.0, high=1.0,
            shape=(MAX_MAP_OPTIONS, MAP_LOOKAHEAD_FLOORS, NUM_MAP_POINT_TYPES),
            dtype=np.float32,
        )
    if include_future_intents:
        schema[OBS_KEY_FUTURE_INTENTS] = spaces.Box(
            low=0.0, high=1.0,
            shape=(MAX_ENEMIES, FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES),
            dtype=np.float32,
        )
    return spaces.Dict(schema)


logger = logging.getLogger(__name__)


class STS2RunEnv(gymnasium.Env):
    """Gymnasium environment for a complete STS2 run.

    Wraps :class:`RunManager` with a ``Discrete(157)`` action space and
    action masking suitable for ``MaskablePPO``.

    Parameters
    ----------
    character_id : str
        Character to play (``"Ironclad"``, ``"Silent"``, etc.).
    ascension_level : int
        Ascension level (0-20).
    max_steps : int
        Maximum environment steps before the episode is truncated.
    max_combat_turns : int
        Maximum turns within a single combat before it is force-ended
        as a loss.
    max_acts : int
        Curriculum cap. ``1`` = Act 1 only (boss clear = full win),
        ``2`` = Act 1+2, ``3`` = full game. Default 3.
    reward_shaping : bool
        When True, the env emits small per-step bonuses for floor
        progression, combat wins, and act-boss kills on top of the sparse
        +/- 1 terminal reward. See ``SHAPING_*`` constants for weights.
    terminate_after_first_combat : bool
        Curriculum stage 0 mode. When True, the env terminates as a
        full win immediately after the agent wins its first combat
        (skipping all subsequent meta-game phases). This isolates the
        combat-decision learning problem so the policy can warm up on the
        easy task before being transferred to full-run training.
    boss_practice_mode : bool
        Stage-0 specialization. When True, skip the map phase at reset
        and immediately spawn an Act-1 boss combat, drilling the agent
        on the bottleneck encounter. Implies ``terminate_after_first_combat=True``
        and overrides the encounter pool to ``"boss"``.
    include_deck_features : bool
        When True, the obs Dict gains a ``deck_counts`` slice (one
        normalized count per card id). Off by default to preserve
        backward-compatibility with checkpoints trained without it.
    enable_neow : bool
        When True (default), the run starts with the Neow blessing event
        (3 relic options: 2 positive + 1 cursed) like a real STS2 run.
        Set False to start directly at the first map choice -- useful for
        tests and for backward compatibility with checkpoints trained
        without the Neow phase.
    include_map_options : bool
        Opt-in. Adds ``map_options`` to obs (5 reachable next-nodes x 8
        type one-hot) so the policy can pick routes with HP-aware
        reasoning. Off by default to keep older checkpoints loadable.
    include_deck_upgrade_counts : bool
        Opt-in. Adds ``deck_upgraded_counts`` (per-card count of UPGRADED
        copies in the deck, normalized). Pairs naturally with
        ``include_deck_features``; without it the policy can't tell
        Strike from Strike+ in the deck (which can play very differently
        -- changed costs, removed exhaust, bigger damage).
    render_mode : str or None
        ``"ansi"`` for text rendering.

    Notes
    -----
    Episode end contract (Gymnasium termination convention): once ``step()``
    returns ``terminated=True`` or ``truncated=True`` the episode is over and
    the wrapped :class:`RunManager` is frozen -- any further ``step()`` call
    raises :class:`gymnasium.error.ClosedEnvironmentError`; ``reset()``
    starts a new episode and clears the flag.  On truncation (``step_count``
    reaches ``max_steps``) the run is judged a loss internally via
    ``RunState.lose_run()`` (matching the ``-1`` timeout reward and stopping
    the simulation from advancing), but the Gymnasium signal on that final
    step stays ``truncated=True`` with ``terminated=False``: ``is_over`` is
    the run layer's own loss state, and the environment keeps reporting the
    Gymnasium terminated/truncated separation unchanged.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        character_id: str = "Ironclad",
        ascension_level: int = 0,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_combat_turns: int = DEFAULT_MAX_COMBAT_TURNS,
        max_acts: int = 3,
        reward_shaping: bool = False,
        terminate_after_first_combat: bool = False,
        boss_practice_mode: bool = False,
        include_deck_features: bool = False,
        enable_neow: bool = True,
        include_map_options: bool = False,
        include_deck_upgrade_counts: bool = False,
        include_enemy_rich_features: bool = False,
        include_pile_contents: bool = False,
        include_map_lookahead: bool = False,
        include_future_intents: bool = False,
        heuristic_shaping: bool = False,
        end_on_act_clear: bool = False,
        render_mode: str | None = None,
    ):
        super().__init__()
        warn_if_missing()

        self.include_deck_features = include_deck_features
        self.include_map_options = include_map_options
        self.include_deck_upgrade_counts = include_deck_upgrade_counts
        self.include_enemy_rich_features = include_enemy_rich_features
        self.include_pile_contents = include_pile_contents
        self.include_map_lookahead = include_map_lookahead
        self.include_future_intents = include_future_intents
        # Heuristic-shaped reward (off by default). Encodes the
        # "prefer turns that kill an enemy w/o taking big damage" prior
        # from bottled_ai. Stacks with reward_shaping; only fires inside
        # combat steps.
        self.heuristic_shaping = heuristic_shaping
        self.observation_space = _build_observation_space(
            include_deck_features=include_deck_features,
            include_map_options=include_map_options,
            include_deck_upgrade_counts=include_deck_upgrade_counts,
            include_enemy_rich_features=include_enemy_rich_features,
            include_pile_contents=include_pile_contents,
            include_map_lookahead=include_map_lookahead,
            include_future_intents=include_future_intents,
        )
        self.action_space = spaces.Discrete(_LAYOUT.total_actions)

        self._character_id = character_id
        self._ascension_level = ascension_level
        self.max_steps = max_steps
        self.max_combat_turns = max_combat_turns
        self.max_acts = max_acts
        self.end_on_act_clear = end_on_act_clear
        self.reward_shaping = reward_shaping
        # boss_practice_mode implies one-combat-per-episode against a boss.
        self.boss_practice_mode = boss_practice_mode
        self.terminate_after_first_combat = (
            terminate_after_first_combat or boss_practice_mode
        )
        # Neow doesn't make sense in boss-only practice (no map to skip).
        self.enable_neow = enable_neow and not boss_practice_mode
        self.render_mode = render_mode

        # Mutable state -- set during reset()
        self._mgr: RunManager | None = None
        self._step_count: int = 0
        # Shaping bookkeeping (only used when reward_shaping=True).
        self._prev_total_floor: int = 0
        self._prev_act_index: int = 0
        self._prev_combat_id: int | None = None
        self._prev_combat_was_over: bool = True
        self._prev_hp_ratio: float = 1.0
        self._prev_total_enemy_hp: int = 0
        # Heuristic-shaping bookkeeping: track previous-step combat state so
        # _compute_shaping_bonus can detect "killed an enemy this step".
        self._prev_alive_enemy_count: int = 0
        self._prev_player_hp: int = 0
        # Extended heuristic tracking (pre-boss rest, curse pick)
        self._prev_curse_count: int = 0
        self._prev_phase_was_rest: bool = False
        self._prev_floor: int = 0
        # Curriculum stage-0 bookkeeping.
        self._was_in_combat_phase: bool = False
        #: Set when the episode ends (terminated or truncated). While set,
        #: step() raises ClosedEnvironmentError and the run manager is frozen.
        self._episode_ended: bool = False

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        run_seed = int(self.np_random.integers(0, INT_MAX_EXCLUSIVE))
        force_pool = "boss" if self.boss_practice_mode else None
        self._mgr = RunManager(
            seed=run_seed,
            character_id=self._character_id,
            ascension_level=self._ascension_level,
            max_acts=self.max_acts,
            force_encounter_pool=force_pool,
            start_with_neow=self.enable_neow,
        )
        self._step_count = 0
        self._episode_ended = False

        if self.boss_practice_mode:
            # Skip map navigation -- spawn the boss encounter directly.
            self._mgr.start_combat_practice(room_type=RoomType.BOSS)

        # Reset shaping bookkeeping to the initial state.
        rs = self._mgr.run_state
        self._prev_total_floor = rs.total_floor
        self._prev_act_index = rs.current_act_index
        self._prev_combat_id = None
        self._prev_combat_was_over = True
        self._prev_hp_ratio = (
            rs.player.current_hp / rs.player.max_hp if rs.player.max_hp > 0 else 0.0
        )
        self._prev_total_enemy_hp = self._compute_total_enemy_hp()
        # Heuristic shaping bookkeeping
        combat = self._mgr.get_combat_state()
        self._prev_alive_enemy_count = (
            len([e for e in combat.alive_enemies]) if combat is not None else 0
        )
        self._prev_player_hp = rs.player.current_hp
        # Extended heuristic trackers
        from sts2_env.core.enums import CardType
        self._prev_curse_count = sum(
            1 for c in rs.player.deck if c.card_type == CardType.CURSE
        )
        self._prev_phase_was_rest = (self._mgr.phase == RunManager.PHASE_REST_SITE)
        self._prev_floor = rs.total_floor
        # Curriculum stage-0 bookkeeping.
        self._was_in_combat_phase = (self._mgr.phase == RunManager.PHASE_COMBAT)

        obs = self._encode_obs()
        info = self._build_info()
        return obs, info

    def step(
        self, action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._episode_ended:
            raise gymnasium.error.ClosedEnvironmentError(
                "STS2RunEnv episode has ended (terminated or truncated); "
                "call reset() before stepping again."
            )
        assert self._mgr is not None, "Must call reset() before step()"
        self._step_count += 1

        reward = 0.0
        phase = self._mgr.phase
        actions = self._mgr.get_available_actions()

        # ---- dispatch action to RunManager ----
        try:
            if phase != RunManager.PHASE_COMBAT and any(a.get("action") in {"choose", "confirm_choice"} for a in actions):
                self._step_noncombat_choice(action)
            elif phase == RunManager.PHASE_COMBAT:
                self._step_combat(action)
            elif phase == RunManager.PHASE_MAP_CHOICE:
                self._step_map_choice(action)
            elif phase == RunManager.PHASE_CARD_REWARD:
                self._step_card_reward(action)
            elif phase == RunManager.PHASE_BOSS_RELIC:
                self._step_boss_relic(action)
            elif phase == RunManager.PHASE_SHOP:
                self._step_shop(action)
            elif phase == RunManager.PHASE_REST_SITE:
                self._step_rest_site(action)
            elif phase == RunManager.PHASE_EVENT:
                self._step_event(action)
            elif phase == RunManager.PHASE_TREASURE:
                self._step_treasure()
        except Exception:
            # Set STS2_STRICT=1 (env var) during development to surface
            # simulator bugs instead of silently force-losing the run --
            # otherwise the policy gets a false -1 signal and learns to
            # avoid the correct action. In production training the
            # default-swallow keeps episodes finishing.
            if os.environ.get("STS2_STRICT") == "1":
                raise
            logger.exception("STS2RunEnv.step failed during phase %s with action %s", phase, action)
            if not self._mgr.is_over:
                self._mgr.run_state.lose_run()

        # ---- curriculum stage-0: terminate as win after first combat win ----
        # Detect rising edge from "in combat" to "not in combat" without a death:
        # that transition means the agent just won the combat.
        if self.terminate_after_first_combat and not self._mgr.is_over:
            now_in_combat = (self._mgr.phase == RunManager.PHASE_COMBAT)
            if self._was_in_combat_phase and not now_in_combat:
                self._mgr.run_state.is_over = True
                self._mgr.run_state.player_won = True
            self._was_in_combat_phase = now_in_combat

        # ---- max_acts=1 early termination on boss clear ----
        # When the agent only ever plays a single act, the BOSS_RELIC pick and
        # any post-boss multi-card relic resolution (e.g. ASTROLABE's "choose
        # 3 colorless rares") produce 40+ extra steps with no useful training
        # signal -- the run is already a win and we never use the new deck.
        # Detect "boss just defeated" via the BOSS_RELIC phase entry and end
        # the episode immediately as a win. Opt-in so existing curricula are
        # unaffected.
        if (
            self.end_on_act_clear
            and self.max_acts == 1
            and not self._mgr.is_over
            and self._mgr.phase == RunManager.PHASE_BOSS_RELIC
        ):
            self._mgr.run_state.is_over = True
            self._mgr.run_state.player_won = True

        # ---- terminal conditions ----
        terminated = self._mgr.is_over
        truncated = False

        if not terminated and self._step_count >= self.max_steps:
            truncated = True

        if truncated:
            # Timeout is judged as a loss (matches the -1 timeout reward):
            # end the run at the run-layer so no further simulation state
            # advances.  The Gymnasium signal on this final step stays
            # truncated=True / terminated=False (see class docstring).
            self._mgr.run_state.lose_run()
        if terminated or truncated:
            self._episode_ended = True

        if terminated:
            reward = REWARD_WIN if self._mgr.player_won else REWARD_DEATH
        elif truncated:
            reward = REWARD_TIMEOUT

        # ---- reward shaping (additive, only when enabled) ----
        if self.reward_shaping:
            reward += self._compute_shaping_bonus(terminated)
        # Heuristic shaping is independent: encodes a domain prior
        # ("prefer turns that kill enemies cheaply" + "rest before the
        # boss" + "don't pick curses"). Fires on every step; in-combat
        # signals use _prev_alive_enemy_count / _prev_player_hp, while
        # rest/curse signals work on non-combat phases too.
        if self.heuristic_shaping:
            reward += self._compute_heuristic_bonus()

        obs = self._encode_obs()
        info = self._build_info()
        return obs, float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """Return a boolean mask over the unified discrete action space.

        Required by *sb3-contrib* ``MaskablePPO``.
        """
        layout = _LAYOUT
        mask = np.zeros(layout.total_actions, dtype=np.int8)

        if self._mgr is None or self._episode_ended or self._mgr.is_over:
            # Fallback: unmask a single action so sampling never fails.
            mask[0] = 1
            return mask

        phase = self._mgr.phase
        actions = self._mgr.get_available_actions()

        if phase != RunManager.PHASE_COMBAT and any(a.get("action") in {"choose", "confirm_choice"} for a in actions):
            if any(a.get("action") == "confirm_choice" for a in actions):
                mask[layout.combat_start] = 1
            choose_actions = [a for a in actions if a.get("action") == "choose"]
            for i in range(min(len(choose_actions), layout.combat_size - 1)):
                mask[layout.combat_start + 1 + i] = 1
        elif phase == RunManager.PHASE_COMBAT:
            combat = self._mgr.get_combat_state()
            if combat is not None:
                selected_action = next(
                    (a for a in actions if a.get("action") == "select_player" and a.get("selected")),
                    None,
                )
                selected_owner = combat.primary_player
                if selected_action is not None:
                    for state in combat.combat_player_states:
                        if state.player_state.player_id == selected_action.get("player_id"):
                            selected_owner = state.creature
                            break
                combat_mask = get_action_mask(combat, owner=selected_owner)
                available_combat_slots = max(0, len(mask) - layout.combat_start)
                n = min(len(combat_mask), layout.combat_size, available_combat_slots)
                mask[layout.combat_start: layout.combat_start + n] = combat_mask[:n]
                select_actions = [
                    a for a in actions if a.get("action") == "select_player"
                ]
                for i in range(min(len(select_actions), layout.player_select_size)):
                    mask[layout.player_select_start + i] = 1
            else:
                mask[layout.combat_start] = 1  # end turn fallback

        elif phase == RunManager.PHASE_MAP_CHOICE:
            n = min(len(actions), layout.map_size)
            for i in range(n):
                mask[layout.map_start + i] = 1

        elif phase == RunManager.PHASE_CARD_REWARD:
            if any(a.get("action") == "pick_potion" for a in actions):
                mask[layout.card_reward_start] = 1
                mask[layout.card_reward_start + 3] = 1
            elif any(a.get("action") == "pick_relic_reward" for a in actions):
                # Relic rewards (Neow blessing, event drops, treasure) are
                # forced collect in real STS2 -- the player can't "skip
                # this relic" -- so only expose the PICK action. Previously
                # SKIP was also unmasked, which let early policies miss the
                # free Neow relic and pollute their starting inventory.
                mask[layout.card_reward_start] = 1
            elif any(a.get("action") == "pick_card_bundle" for a in actions):
                # Card bundles (Scroll Boxes): pick one bundle. RunManager
                # lists "skip" only when the reward is skippable.
                n_bundles = sum(1 for a in actions if a.get("action") == "pick_card_bundle")
                for i in range(min(n_bundles, 3)):
                    mask[layout.card_reward_start + i] = 1
                if any(a.get("action") == "skip" for a in actions):
                    mask[layout.card_reward_start + 3] = 1
            else:
                mask[layout.card_reward_start + 3] = 1
                pick_actions = [a for a in actions if a.get("action") == "pick_card"]
                for i in range(min(len(pick_actions), 3)):
                    mask[layout.card_reward_start + i] = 1
                extra_cards = max(0, len(pick_actions) - 3)
                for i in range(min(extra_cards, layout.card_reward_extra_size)):
                    mask[layout.card_reward_extra_start + i] = 1
                if any(a.get("action") == "reroll_card_reward" for a in actions):
                    mask[layout.card_reward_reroll] = 1

        elif phase == RunManager.PHASE_BOSS_RELIC:
            n = min(
                sum(1 for a in actions if a.get("action") == "pick_relic"),
                layout.boss_relic_size,
            )
            for i in range(n):
                mask[layout.boss_relic_start + i] = 1

        elif phase == RunManager.PHASE_SHOP:
            # Action 0 = leave (always valid when in shop)
            mask[layout.shop_start] = 1
            self._mask_shop(actions, mask)

        elif phase == RunManager.PHASE_REST_SITE:
            rest_actions = [
                a for a in actions if a.get("action") == "rest_option"
            ]
            for i in range(min(len(rest_actions), layout.rest_size)):
                mask[layout.rest_start + i] = 1

        elif phase == RunManager.PHASE_EVENT:
            event_actions = [
                a for a in actions if a.get("action") == "event_choice"
            ]
            for i in range(min(len(event_actions), layout.event_size)):
                mask[layout.event_start + i] = 1

        elif phase == RunManager.PHASE_TREASURE:
            mask[layout.treasure_start] = 1

        # Safety: guarantee at least one action is unmasked.
        if mask.sum() == 0:
            mask[0] = 1

        return mask

    # ------------------------------------------------------------------
    # Action dispatch helpers
    # ------------------------------------------------------------------

    def _handle_stuck_phase(self, phase_name: str) -> None:
        """Handle a phase where ``get_available_actions()`` returned empty.

        Without this, the step is a silent no-op: same obs, same mask, same
        argmax action -> infinite loop until ``max_steps`` truncation. That
        bug is consistent with the deterministic eval reward staying pinned at
        ``-0.97`` (i.e. ``REWARD_DEATH + SHAPING_FLOOR_BONUS * 1``).

        Behavior:
          - REST_SITE with no enabled options: known sim edge case (all
            rest options exhausted but phase didn't advance). Treat it as
            "leave the rest site" and transition to map_choice -- this is
            what the player would do in the real game and avoids killing
            the training episode for an unimportant transition bug.
          - ``STS2_STRICT=1`` for other phases: raise so the simulator bug
            surfaces.
          - otherwise: force-lose the run so the episode terminates with a
            real ``-1``, and the next reset starts fresh.
        """
        msg = f"STS2RunEnv: phase {phase_name} produced no valid actions"
        if phase_name == "REST_SITE" and self._mgr is not None:
            # Quietly advance to map_choice; don't pollute training with a
            # forced loss on what's effectively a "phase already done" state.
            logger.warning(msg + " - auto-advancing to map_choice")
            self._mgr._enter_map_choice()  # noqa: SLF001
            return
        if os.environ.get("STS2_STRICT") == "1":
            raise RuntimeError(msg)
        logger.warning(msg + " - force-losing run to avoid infinite loop")
        if self._mgr is not None and not self._mgr.is_over:
            self._mgr.run_state.lose_run()

    def _step_combat(self, action: int) -> None:
        """Translate a unified action index into a RunManager combat action."""
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        combat = mgr.get_combat_state()
        if combat is None or combat.is_over:
            return

        if layout.player_select_start <= action < layout.player_select_start + layout.player_select_size:
            select_actions = [
                a for a in mgr.get_available_actions()
                if a.get("action") == "select_player"
            ]
            idx = action - layout.player_select_start
            if 0 <= idx < len(select_actions):
                mgr.take_action(select_actions[idx])
            return

        local = max(0, min(action - layout.combat_start, layout.combat_size - 1))
        if combat.pending_choice is not None:
            if local == 0:
                mgr.take_action({"action": "confirm_choice"})
            else:
                mgr.take_action({"action": "choose", "index": local - 1})
        else:
            if is_potion_action(local):
                slot_idx, target_idx = action_to_potion_and_target(local)
                if slot_idx is not None:
                    # Through RunManager so a lethal potion resolves the combat.
                    mgr.take_action({
                        "action": "use_potion",
                        "slot_index": slot_idx,
                        "target_index": target_idx,
                    })
            else:
                hand_idx, target_idx = action_to_card_and_target(local)

                if hand_idx is None:
                    mgr.take_action({"action": "end_turn"})
                else:
                    act: dict[str, Any] = {
                        "action": "play_card",
                        "hand_index": hand_idx,
                    }
                    if target_idx is not None:
                        act["target_index"] = target_idx
                    result = mgr.take_action(act)
                    if not result.get("success", True) and not mgr.is_over:
                        if mgr.phase == RunManager.PHASE_COMBAT:
                            combat2 = mgr.get_combat_state()
                            if combat2 is not None and not combat2.is_over:
                                mgr.take_action({"action": "end_turn"})

        # Force-end combat if it exceeds the turn limit.
        if mgr.phase == RunManager.PHASE_COMBAT:
            combat_now = mgr.get_combat_state()
            if (
                combat_now is not None
                and not combat_now.is_over
                and combat_now.turn_count > self.max_combat_turns
            ):
                mgr.run_state.player.current_hp = 0
                mgr.run_state.lose_run()

    def _step_map_choice(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = mgr.get_available_actions()
        if not actions:
            self._handle_stuck_phase("MAP_CHOICE")
            return
        local = max(0, min(action - layout.map_start, len(actions) - 1))
        mgr.take_action(actions[local])

    def _step_card_reward(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = mgr.get_available_actions()
        if any(a.get("action") == "pick_potion" for a in actions):
            local = action - layout.card_reward_start
            if local == 0:
                mgr.take_action({"action": "pick_potion"})
            else:
                mgr.take_action({"action": "skip_potion"})
            return
        if any(a.get("action") == "pick_relic_reward" for a in actions):
            local = action - layout.card_reward_start
            if local == 0:
                mgr.take_action({"action": "pick_relic_reward"})
            else:
                mgr.take_action({"action": "skip_relic"})
            return
        n_bundles = sum(1 for a in actions if a.get("action") == "pick_card_bundle")
        if n_bundles:
            local = action - layout.card_reward_start
            if local == 3 and any(a.get("action") == "skip" for a in actions):
                mgr.take_action({"action": "skip"})
            else:
                index = max(0, min(local, n_bundles - 1))
                mgr.take_action({"action": "pick_card_bundle", "index": index})
            return

        if action == layout.card_reward_reroll and any(a.get("action") == "reroll_card_reward" for a in actions):
            mgr.take_action({"action": "reroll_card_reward"})
            return

        if layout.card_reward_extra_start <= action < layout.card_reward_extra_start + layout.card_reward_extra_size:
            mgr.take_action({"action": "pick_card", "index": 3 + (action - layout.card_reward_extra_start)})
            return

        local = action - layout.card_reward_start

        if local == 3 or local < 0 or local > 3:
            # Skip
            mgr.take_action({"action": "skip"})
        else:
            mgr.take_action({"action": "pick_card", "index": local})

    def _step_boss_relic(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        local = max(0, min(action - layout.boss_relic_start, layout.boss_relic_size - 1))
        mgr.take_action({"action": "pick_relic", "index": local})

    def _step_shop(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        local = action - layout.shop_start

        if local <= 0 or local >= layout.shop_size:
            mgr.take_action({"action": "leave_shop"})
            return

        # Map local index to a concrete shop action from RunManager.
        # We build a canonical ordered list of buyable actions and pick by
        # index.  Action 0 = leave (handled above), 1-N = buy items.
        buyable = self._get_shop_buy_actions()
        idx = local - 1
        if 0 <= idx < len(buyable):
            mgr.take_action(buyable[idx])
        else:
            # Index out of range -- just leave the shop.
            mgr.take_action({"action": "leave_shop"})

    def _step_rest_site(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = [
            a for a in mgr.get_available_actions()
            if a.get("action") == "rest_option"
        ]
        if not actions:
            self._handle_stuck_phase("REST_SITE")
            return
        local = max(0, min(action - layout.rest_start, len(actions) - 1))
        mgr.take_action(actions[local])

    def _step_event(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = mgr.get_available_actions()
        if any(a.get("action") in {"choose", "confirm_choice"} for a in actions):
            local = max(0, min(action - layout.combat_start, layout.combat_size - 1))
            if local == 0:
                mgr.take_action({"action": "confirm_choice"})
            else:
                mgr.take_action({"action": "choose", "index": local - 1})
            return

        actions = [
            a for a in actions
            if a.get("action") == "event_choice"
        ]
        if not actions:
            self._handle_stuck_phase("EVENT")
            return
        local = max(0, min(action - layout.event_start, len(actions) - 1))
        mgr.take_action(actions[local])

    def _step_noncombat_choice(self, action: int) -> None:
        mgr = self._mgr
        assert mgr is not None
        layout = _LAYOUT
        local = max(0, min(action - layout.combat_start, layout.combat_size - 1))
        if local == 0:
            mgr.take_action({"action": "confirm_choice"})
        else:
            mgr.take_action({"action": "choose", "index": local - 1})

    def _step_treasure(self) -> None:
        mgr = self._mgr
        assert mgr is not None
        mgr.take_action({"action": "collect"})

    # ------------------------------------------------------------------
    # Shop helpers
    # ------------------------------------------------------------------

    def _get_shop_buy_actions(self) -> list[dict]:
        """Return the ordered list of buyable shop actions (excludes leave)."""
        mgr = self._mgr
        assert mgr is not None
        return [
            a for a in mgr.get_available_actions()
            if a.get("action") not in ("leave_shop",)
        ]

    def _mask_shop(self, actions: list[dict], mask: np.ndarray) -> None:
        """Populate *mask* for shop buy-actions at indices 1..N."""
        layout = _LAYOUT
        buyable = [
            a for a in actions if a.get("action") != "leave_shop"
        ]
        for i in range(min(len(buyable), layout.shop_size - 1)):
            mask[layout.shop_start + 1 + i] = 1

    # ------------------------------------------------------------------
    # Observation encoding
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Reward shaping
    # ------------------------------------------------------------------

    def _compute_total_enemy_hp(self) -> int:
        """Sum of all live enemies' HP in the current combat (0 if no combat)."""
        if self._mgr is None:
            return 0
        combat = self._mgr.get_combat_state()
        if combat is None:
            return 0
        return sum(e.current_hp for e in combat.enemies if e.is_alive)

    def _compute_heuristic_bonus(self) -> float:
        """Heuristic-shaped reward (warm-start prior).

        Encodes bottled_ai's central combat rule into the reward signal:
        "prefer turns that kill an enemy -- unless we take a lot of damage".
        Called on every ``step()`` (combat and non-combat) so that the
        rest/curse heuristics fire on the right transitions (e.g.
        ``REST_SITE -> map_choice``).

        Combat-only:
            - if enemies died this step AND player took < 15% max HP damage:
                +SHAPING_HEURISTIC_KILL_BONUS per kill (full bonus)
            - if enemies died but we took heavy damage:
                +SHAPING_HEURISTIC_RISKY_KILL_BONUS per kill (weak bonus)

        Always-on:
            - Leaving a REST_SITE at total_floor >= 15 (pre-boss rest):
                +SHAPING_HEURISTIC_PREBOSS_REST once per departure.
            - Curse added to the deck since last step:
                -SHAPING_HEURISTIC_CURSE_PICK_PENALTY per curse added.
        """
        assert self._mgr is not None
        combat = self._mgr.get_combat_state()
        rs = self._mgr.run_state
        bonus = 0.0

        # Kill detection (combat-only).
        if combat is None:
            # Reset trackers so a stale combat-end snapshot doesn't fire
            # the kill detector when the next combat starts.
            self._prev_alive_enemy_count = 0
            self._prev_player_hp = rs.player.current_hp
        else:
            cur_alive = len([e for e in combat.alive_enemies])
            cur_hp = combat.player.current_hp
            max_hp = combat.player.max_hp or 1
            kills = self._prev_alive_enemy_count - cur_alive
            hp_loss = self._prev_player_hp - cur_hp
            if kills > 0:
                if hp_loss < max_hp * HEURISTIC_HP_LOSS_FRAC:
                    bonus += SHAPING_HEURISTIC_KILL_BONUS * kills
                else:
                    bonus += SHAPING_HEURISTIC_RISKY_KILL_BONUS * kills
            self._prev_alive_enemy_count = cur_alive
            self._prev_player_hp = cur_hp

        # ---- Extended heuristics (v8) -----------------------------------
        # These fire outside combat too (rest -> map_choice transition,
        # event curse picks happen on non-combat steps), so they must run
        # regardless of whether ``combat`` is currently None.

        # (c) Pre-boss rest: bonus for taking REST at the floor just before
        # the act boss. With max_acts=1 the Act 1 boss sits at total_floor 16,
        # so we reward leaving a rest_site at floor 15. Detect on rising edge
        # (was REST_SITE last step, now isn't) at the right floor.
        is_rest = (self._mgr.phase == RunManager.PHASE_REST_SITE)
        if self._prev_phase_was_rest and not is_rest and self._prev_floor >= 15:
            bonus += SHAPING_HEURISTIC_PREBOSS_REST
        self._prev_phase_was_rest = is_rest

        # (d) Curse pick penalty: if a Curse card got added to the deck this
        # step (e.g. picked Cursed relic, took curse from event), subtract.
        from sts2_env.core.enums import CardType
        cur_curse = sum(1 for c in rs.player.deck if c.card_type == CardType.CURSE)
        if cur_curse > self._prev_curse_count:
            bonus -= SHAPING_HEURISTIC_CURSE_PICK_PENALTY * (cur_curse - self._prev_curse_count)
        self._prev_curse_count = cur_curse

        self._prev_floor = rs.total_floor
        return bonus

    def _compute_shaping_bonus(self, terminated: bool) -> float:
        """Compute the additive shaping bonus and update tracking state.

        Triggered events (each fires at most once per ``step()`` call):
          - Floor advanced: ``SHAPING_FLOOR_BONUS`` per Δfloor.
          - Combat won: ``SHAPING_COMBAT_WIN_BONUS`` on combat-end transition.
          - Act boss cleared (mid-run, not the curriculum-final act):
            ``SHAPING_ACT_CLEAR_BONUS`` once per act advance.
          - HP ratio change: ``SHAPING_HP_DELTA_WEIGHT * Δhp_ratio`` (off by
            default since survival is already implicit in the terminal signal).

        The terminal +/- 1 is left to the caller; this method only adds
        intermediate shaping bonuses.
        """
        assert self._mgr is not None
        rs = self._mgr.run_state
        bonus = 0.0

        # Floor progression
        if rs.total_floor > self._prev_total_floor:
            bonus += SHAPING_FLOOR_BONUS * (rs.total_floor - self._prev_total_floor)

        # Act-clear bonus: only when an act actually advances mid-run
        # (i.e. not when the curriculum cap terminates the episode -- that's
        # handled by the +1 win signal instead).
        if (
            not terminated
            and rs.current_act_index > self._prev_act_index
        ):
            acts_cleared = rs.current_act_index - self._prev_act_index
            bonus += SHAPING_ACT_CLEAR_BONUS * acts_cleared

        # Combat-win detection: transition from "in combat" to "combat just
        # ended and player_won". We snapshot combat state at step start by
        # consulting the manager's current combat handle.
        combat = self._mgr.get_combat_state()
        # A combat instance signals "ended in a win" iff is_over and
        # player_won; we trigger on rising edge to avoid double-counting.
        if combat is not None:
            combat_over_now = combat.is_over
            combat_id_now = id(combat)
            won_this_step = (
                combat_over_now
                and combat.player_won
                and (
                    combat_id_now != self._prev_combat_id
                    or not self._prev_combat_was_over
                )
            )
            if won_this_step:
                bonus += SHAPING_COMBAT_WIN_BONUS
            self._prev_combat_id = combat_id_now
            self._prev_combat_was_over = combat_over_now
        else:
            # No active combat -- if a combat just resolved this step the
            # rising edge above already captured it.
            self._prev_combat_was_over = True

        # HP delta (off by default)
        if SHAPING_HP_DELTA_WEIGHT != 0.0:
            cur_hp_ratio = (
                rs.player.current_hp / rs.player.max_hp
                if rs.player.max_hp > 0
                else 0.0
            )
            bonus += SHAPING_HP_DELTA_WEIGHT * (cur_hp_ratio - self._prev_hp_ratio)
            self._prev_hp_ratio = cur_hp_ratio

        # Enemy-HP damage shaping: positive only (don't penalise enemies
        # spawning via add-monster intents). Critical for boss-practice mode
        # where there is no floor/combat-win signal until the actual kill.
        if SHAPING_ENEMY_DAMAGE_WEIGHT != 0.0:
            cur_total_enemy_hp = self._compute_total_enemy_hp()
            hp_removed = self._prev_total_enemy_hp - cur_total_enemy_hp
            if hp_removed > 0:
                bonus += SHAPING_ENEMY_DAMAGE_WEIGHT * hp_removed
            self._prev_total_enemy_hp = cur_total_enemy_hp

        # Update prev trackers for next step.
        self._prev_total_floor = rs.total_floor
        self._prev_act_index = rs.current_act_index

        return bonus

    def _encode_obs(self) -> dict[str, np.ndarray]:
        """Encode the full run state as a Dict observation.

        Returns a dict with the keys defined in ``OBS_KEY_*`` matching
        ``self.observation_space``. Empty/non-combat phases produce zeroed
        combat slices; the ``run_scalar`` phase one-hot tells the policy
        which slice is meaningful.
        """
        # Pre-allocate zeros for every component so non-combat phases work.
        combat_scalar = np.zeros(COMBAT_SCALAR_SIZE, dtype=np.float32)
        hand_card_ids = np.zeros(MAX_HAND_SIZE, dtype=np.int64)
        hand_card_features = np.zeros((MAX_HAND_SIZE, HAND_CARD_FEATURES), dtype=np.float32)
        pile_summary = np.zeros(PILE_FEATURES, dtype=np.float32)
        enemy_features = np.zeros((MAX_ENEMIES, ENEMY_FEATURES), dtype=np.float32)
        run_scalar = np.zeros(_RUN_SCALAR_STATE_SIZE, dtype=np.float32)
        relics_arr = np.zeros(NUM_RELICS, dtype=np.float32)
        potions_arr = np.zeros(POTION_OBS_SIZE, dtype=np.float32)
        map_options = (
            np.zeros((MAX_MAP_OPTIONS, NUM_MAP_POINT_TYPES), dtype=np.float32)
            if self.include_map_options else None
        )
        deck_counts = (
            np.zeros(NUM_CARD_IDS, dtype=np.float32)
            if self.include_deck_features else None
        )
        deck_upgraded_counts = (
            np.zeros(NUM_CARD_IDS, dtype=np.float32)
            if self.include_deck_upgrade_counts else None
        )
        enemy_rich = (
            np.zeros((MAX_ENEMIES, ENEMY_RICH_FEATURES), dtype=np.float32)
            if self.include_enemy_rich_features else None
        )
        pile_contents = (
            np.zeros((3, NUM_CARD_IDS), dtype=np.float32)
            if self.include_pile_contents else None
        )
        map_lookahead = (
            np.zeros((MAX_MAP_OPTIONS, MAP_LOOKAHEAD_FLOORS, NUM_MAP_POINT_TYPES),
                     dtype=np.float32)
            if self.include_map_lookahead else None
        )
        future_intents = (
            np.zeros((MAX_ENEMIES, FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES),
                     dtype=np.float32)
            if self.include_future_intents else None
        )

        mgr = self._mgr
        if mgr is None:
            out = {
                OBS_KEY_COMBAT_SCALAR: combat_scalar,
                OBS_KEY_HAND_CARD_IDS: hand_card_ids,
                OBS_KEY_HAND_CARD_FEATURES: hand_card_features,
                OBS_KEY_PILE_SUMMARY: pile_summary,
                OBS_KEY_ENEMY_FEATURES: enemy_features,
                OBS_KEY_RUN_SCALAR: run_scalar,
                OBS_KEY_RELICS: relics_arr,
                OBS_KEY_POTIONS: potions_arr,
            }
            if self.include_map_options:
                out[OBS_KEY_MAP_OPTIONS] = map_options
            if self.include_deck_features:
                out[OBS_KEY_DECK_COUNTS] = deck_counts
            if self.include_deck_upgrade_counts:
                out[OBS_KEY_DECK_UPGRADED_COUNTS] = deck_upgraded_counts
            if self.include_enemy_rich_features:
                out[OBS_KEY_ENEMY_RICH_FEATURES] = enemy_rich
            if self.include_pile_contents:
                out[OBS_KEY_PILE_CONTENTS] = pile_contents
            if self.include_map_lookahead:
                out[OBS_KEY_MAP_LOOKAHEAD] = map_lookahead
            return out

        # ---- Combat slices (only meaningful during combat phase) ----
        combat = mgr.get_combat_state()
        if combat is not None:
            combat_scalar = encode_combat_scalar(combat)
            hand_card_ids = encode_hand_card_ids(combat)
            hand_card_features = encode_hand_card_features(combat)
            pile_summary = encode_pile_summary(combat)
            enemy_features = encode_enemy_features(combat)
            if self.include_enemy_rich_features:
                enemy_rich = encode_enemy_rich_features(combat)
            if self.include_pile_contents:
                pile_contents = encode_pile_contents(combat)
            if self.include_future_intents:
                future_intents = encode_future_intents(combat)

        # ---- Run-level scalar state (20 dims) ----
        rs = mgr.run_state
        player = rs.player

        run_scalar[0] = rs.current_act_index / OBS_CURRENT_ACT_SCALE
        run_scalar[1] = rs.total_floor / OBS_TOTAL_FLOOR_SCALE
        run_scalar[2] = rs.act_floor / OBS_ACT_FLOOR_SCALE
        run_scalar[3] = player.current_hp / max(player.max_hp, 1)
        run_scalar[4] = player.gold / OBS_GOLD_SCALE
        run_scalar[5] = len(player.deck) / OBS_DECK_SIZE_SCALE
        run_scalar[6] = len(rs.relics) / OBS_RELIC_COUNT_SCALE

        num_potions = sum(1 for p in player.potions if p is not None)
        max_slots = max(player.max_potion_slots, 1)
        run_scalar[7] = num_potions / max_slots
        run_scalar[8] = player.max_potion_slots / OBS_MAX_POTION_SLOTS_SCALE

        phase_idx = _PHASE_INDEX.get(mgr.phase, 0)
        run_scalar[9 + phase_idx] = 1.0

        run_scalar[17] = rs.ascension_level / OBS_ASCENSION_SCALE
        room = mgr._current_room_type
        run_scalar[18] = 1.0 if room == RoomType.ELITE else 0.0
        run_scalar[19] = 1.0 if room == RoomType.BOSS else 0.0

        # ---- Relics multi-hot + potions slot one-hot ----
        relics_arr = encode_relics(rs.relics)
        potions_arr = encode_potions(player.potions)

        # ---- Map options (one-hot per reachable next node) ----
        if self.include_map_options and map_options is not None and mgr.phase == RunManager.PHASE_MAP_CHOICE:
            for slot, action_dict in enumerate(mgr.get_available_actions()):
                if slot >= MAX_MAP_OPTIONS:
                    break
                point_type = action_dict.get("point_type")
                idx = _MAP_POINT_TYPE_INDEX.get(point_type)
                if idx is not None:
                    map_options[slot, idx] = 1.0

        # ---- Map look-ahead (multi-hot of node types per depth per branch) ----
        if (
            self.include_map_lookahead
            and map_lookahead is not None
            and mgr.phase == RunManager.PHASE_MAP_CHOICE
        ):
            act_map = rs.map
            if act_map is not None:
                for slot, action_dict in enumerate(mgr.get_available_actions()):
                    if slot >= MAX_MAP_OPTIONS:
                        break
                    coord_tuple = action_dict.get("coord")
                    if coord_tuple is None:
                        continue
                    # action_dict["coord"] is (col, row)
                    from sts2_env.map.map_point import MapCoord
                    start_coord = MapCoord(col=coord_tuple[0], row=coord_tuple[1])
                    start_point = act_map.get_point(start_coord)
                    if start_point is None:
                        continue
                    # BFS by depth; collect node types at each depth.
                    frontier = [start_point]
                    for depth in range(MAP_LOOKAHEAD_FLOORS):
                        for point in frontier:
                            type_idx = _MAP_POINT_TYPE_INDEX.get(point.point_type.name)
                            if type_idx is not None:
                                map_lookahead[slot, depth, type_idx] = 1.0
                        # Expand to next-floor children (use set to dedupe).
                        next_frontier = []
                        seen = set()
                        for point in frontier:
                            for child in point.children:
                                key = (child.col, child.row)
                                if key in seen:
                                    continue
                                seen.add(key)
                                next_frontier.append(child)
                        frontier = next_frontier
                        if not frontier:
                            break

        # ---- Optional deck-composition slice ----
        if self.include_deck_features and deck_counts is not None:
            for card in player.deck:
                idx = _CARD_ID_TO_INT_IDX.get(card.card_id)
                if idx is not None:
                    deck_counts[idx] += 1.0 / DECK_COUNT_NORMALIZER
            np.clip(deck_counts, 0.0, 1.0, out=deck_counts)

        # ---- Optional upgraded-count slice (subset of deck_counts) ----
        if self.include_deck_upgrade_counts and deck_upgraded_counts is not None:
            for card in player.deck:
                if not card.upgraded:
                    continue
                idx = _CARD_ID_TO_INT_IDX.get(card.card_id)
                if idx is not None:
                    deck_upgraded_counts[idx] += 1.0 / DECK_COUNT_NORMALIZER
            np.clip(deck_upgraded_counts, 0.0, 1.0, out=deck_upgraded_counts)

        # Clip the float-valued slices to declared bounds; int slice unaffected.
        np.clip(combat_scalar, OBS_VALUE_LOW, OBS_VALUE_HIGH, out=combat_scalar)
        np.clip(hand_card_features, OBS_VALUE_LOW, OBS_VALUE_HIGH, out=hand_card_features)
        np.clip(pile_summary, OBS_VALUE_LOW, OBS_VALUE_HIGH, out=pile_summary)
        np.clip(enemy_features, OBS_VALUE_LOW, OBS_VALUE_HIGH, out=enemy_features)
        np.clip(run_scalar, OBS_VALUE_LOW, OBS_VALUE_HIGH, out=run_scalar)

        out = {
            OBS_KEY_COMBAT_SCALAR: combat_scalar,
            OBS_KEY_HAND_CARD_IDS: hand_card_ids,
            OBS_KEY_HAND_CARD_FEATURES: hand_card_features,
            OBS_KEY_PILE_SUMMARY: pile_summary,
            OBS_KEY_ENEMY_FEATURES: enemy_features,
            OBS_KEY_RUN_SCALAR: run_scalar,
            OBS_KEY_RELICS: relics_arr,
            OBS_KEY_POTIONS: potions_arr,
        }
        if self.include_map_options and map_options is not None:
            out[OBS_KEY_MAP_OPTIONS] = map_options
        if self.include_deck_features and deck_counts is not None:
            out[OBS_KEY_DECK_COUNTS] = deck_counts
        if self.include_deck_upgrade_counts and deck_upgraded_counts is not None:
            out[OBS_KEY_DECK_UPGRADED_COUNTS] = deck_upgraded_counts
        if self.include_enemy_rich_features and enemy_rich is not None:
            out[OBS_KEY_ENEMY_RICH_FEATURES] = enemy_rich
        if self.include_pile_contents and pile_contents is not None:
            out[OBS_KEY_PILE_CONTENTS] = pile_contents
        if self.include_map_lookahead and map_lookahead is not None:
            out[OBS_KEY_MAP_LOOKAHEAD] = map_lookahead
        if self.include_future_intents and future_intents is not None:
            out[OBS_KEY_FUTURE_INTENTS] = future_intents
        return out

    # ------------------------------------------------------------------
    # Info dict
    # ------------------------------------------------------------------

    def _build_info(self) -> dict[str, Any]:
        """Build the ``info`` dict returned by ``reset()`` and ``step()``."""
        info: dict[str, Any] = {"action_mask": self.action_masks()}
        if self._mgr is not None:
            rs = self._mgr.run_state
            info.update({
                "phase": self._mgr.phase,
                "act": rs.current_act_index,
                "floor": rs.total_floor,
                "hp": rs.player.current_hp,
                "max_hp": rs.player.max_hp,
                "gold": rs.player.gold,
                "deck_size": len(rs.player.deck),
                "relics": len(rs.relics),
                "step": self._step_count,
                # Episode-end signals (read by WinRateCallback). is_over is True
                # only on real run termination; truncated_by_max_steps lets
                # callbacks distinguish "died" from "stuck in loop and timed out".
                "is_over": self._mgr.is_over,
                "player_won": bool(self._mgr.player_won),
                "truncated_by_max_steps": (
                    not self._mgr.is_over and self._step_count >= self.max_steps
                ),
            })
        return info

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(self) -> str | None:
        if self.render_mode != "ansi" or self._mgr is None:
            return None
        s = self._mgr.summary()
        lines = [
            "=== STS2 Run ===",
            f"Phase: {s['phase']}  |  Act {s['act']}  Floor {s['floor']}",
            f"HP: {s['hp']}  Gold: {s['gold']}  Deck: {s['deck_size']}",
            f"Relics: {s['relics']}",
            f"Step: {self._step_count}",
        ]
        combat = self._mgr.get_combat_state()
        if combat is not None:
            lines.append(str(combat))
        return "\n".join(lines)
