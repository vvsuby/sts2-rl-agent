"""Observation space encoding.

This module provides **two** representations of the combat state:

1. ``encode_observation(combat)`` -- compact flat ``float32`` vector of size
   ``OBS_SIZE`` (= 131). Kept for backward compatibility with the
   single-combat env and the real-game bridge.

2. ``encode_*`` component functions that return separate ``numpy.ndarray``
   pieces suitable for assembling a ``gymnasium.spaces.Dict`` observation.
   The full-run env uses these to expose card identities as integers
   (for an :class:`nn.Embedding` lookup inside a custom feature extractor)
   instead of the lossy normalised-index scalar used by ``encode_observation``.

Component dims (Dict path):
  combat_scalar:       4 (player) + 6 (powers)              = 10
  hand_card_ids:       MAX_HAND_SIZE                        = 10 (int64)
  hand_card_features:  MAX_HAND_SIZE * HAND_CARD_FEATURES   = 180
  pile_summary:        PILE_FEATURES                        = 6
  enemy_features:      MAX_ENEMIES * ENEMY_FEATURES         = 65
"""

from __future__ import annotations

import numpy as np

from sts2_env.core.combat import CombatState
from sts2_env.core.enums import CardId, CardType, IntentType, PowerId, TargetType
from sts2_env.core.constants import MAX_HAND_SIZE, MAX_ENEMIES

# Card IDs list for normalised encoding
CARD_IDS = list(CardId)
NUM_CARD_IDS = len(CARD_IDS)
_CARD_ID_TO_IDX = {cid: i for i, cid in enumerate(CARD_IDS)}

# Embedding-friendly integer ID space: 0 = "empty slot" (padding), 1..NUM_CARD_IDS = real cards.
CARD_ID_VOCAB_SIZE = NUM_CARD_IDS + 1  # includes the empty-slot sentinel
EMPTY_CARD_ID = 0


def card_id_to_int(card_id: CardId) -> int:
    """Map a ``CardId`` to its 1-indexed embedding slot (reserves 0 for empty)."""
    return _CARD_ID_TO_IDX[card_id] + 1

# Player powers to track (6)
PLAYER_POWERS = [
    PowerId.STRENGTH, PowerId.DEXTERITY, PowerId.VULNERABLE,
    PowerId.WEAK, PowerId.FRAIL, PowerId.ARTIFACT,
]
NUM_PLAYER_POWERS = len(PLAYER_POWERS)

# Intent types for one-hot (5)
INTENT_TYPES = [
    IntentType.ATTACK, IntentType.MULTI_ATTACK, IntentType.DEFEND,
    IntentType.BUFF, IntentType.DEBUFF,
]
NUM_INTENT_TYPES = len(INTENT_TYPES)

# Per-card features in hand (flat-vector / backward-compat path)
CARD_FEATURES = 5  # card_id_norm, cost, damage, block, is_attack

# Per-card features for the Dict path (companion to hand_card_ids).
# Layout (HAND_CARD_FEATURES = 18 floats):
#   0:  cost / 5.0
#   1:  base_damage / 50.0
#   2:  base_block / 50.0
#   3:  upgraded                          (0/1)
#   4:  is_attack                         (0/1)
#   5:  is_skill                          (0/1)
#   6:  is_power                          (0/1)
#   7:  is_status                         (0/1)
#   8:  is_curse                          (0/1)
#   9:  exhausts                          (0/1)
#  10:  is_ethereal                       (0/1)
#  11:  is_retain                         (0/1)
#  12:  has_energy_cost_x                 (0/1)
#  13:  target_self                       (0/1)
#  14:  target_any_enemy                  (0/1)
#  15:  target_all_enemies                (0/1)
#  16:  target_any_ally                   (0/1)
#  17:  target_none                       (0/1)
HAND_CARD_FEATURES = 18

# Per-enemy features
# alive(1) + hp%(1) + block(1) + intent_onehot(5) + intent_dmg(1) + intent_hits(1) + vuln(1) + weak(1) + str(1)
ENEMY_FEATURES = 1 + 1 + 1 + NUM_INTENT_TYPES + 1 + 1 + 1 + 1 + 1  # = 13

# Pile summary features
PILE_FEATURES = 6  # draw_size, discard_size, exhaust_size, reserved x3

# Player scalar (HP/block/energy + powers)
COMBAT_SCALAR_SIZE = 4 + NUM_PLAYER_POWERS  # = 10

# Flat-vector backward-compat size
OBS_SIZE = (
    4                                  # player state
    + NUM_PLAYER_POWERS                # player powers (6)
    + MAX_HAND_SIZE * CARD_FEATURES    # hand cards (50)
    + PILE_FEATURES                    # pile summaries (6)
    + MAX_ENEMIES * ENEMY_FEATURES     # enemies (65)
)  # = 131


def encode_observation(combat: CombatState) -> np.ndarray:
    """Encode combat state as a compact flat float32 vector."""
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    idx = 0

    # --- Player state (4) ---
    obs[idx] = combat.player.current_hp / combat.player.max_hp if combat.player.max_hp > 0 else 0.0
    obs[idx + 1] = combat.player.block / 50.0
    obs[idx + 2] = combat.energy / 10.0
    obs[idx + 3] = combat.max_energy / 10.0
    idx += 4

    # --- Player powers (6) ---
    for pid in PLAYER_POWERS:
        obs[idx] = combat.player.get_power_amount(pid) / 20.0
        idx += 1

    # --- Hand cards (10 * 5 = 50) ---
    for i in range(MAX_HAND_SIZE):
        if i < len(combat.hand):
            card = combat.hand[i]
            obs[idx] = (_CARD_ID_TO_IDX.get(card.card_id, 0) + 1) / (NUM_CARD_IDS + 1)
            obs[idx + 1] = max(0, card.cost) / 5.0
            obs[idx + 2] = (card.base_damage or 0) / 50.0
            obs[idx + 3] = (card.base_block or 0) / 50.0
            obs[idx + 4] = 1.0 if card.is_attack else 0.0
        idx += CARD_FEATURES

    # --- Pile summaries (6) ---
    obs[idx] = len(combat.draw_pile) / 20.0
    obs[idx + 1] = len(combat.discard_pile) / 20.0
    obs[idx + 2] = len(combat.exhaust_pile) / 20.0
    # Keep the last three pile-summary dimensions zeroed so simulator and
    # bridge observations stay aligned even though the bridge only exposes
    # aggregate pile counts.
    obs[idx + 3] = 0.0
    obs[idx + 4] = 0.0
    obs[idx + 5] = 0.0
    idx += PILE_FEATURES

    # --- Enemies (5 * 13 = 65) ---
    for i in range(MAX_ENEMIES):
        if i < len(combat.enemies):
            enemy = combat.enemies[i]
            obs[idx] = 1.0 if enemy.is_alive else 0.0
            obs[idx + 1] = enemy.current_hp / enemy.max_hp if enemy.max_hp > 0 else 0.0
            obs[idx + 2] = enemy.block / 50.0

            # Intent encoding (one-hot + damage + hits)
            ai = combat.enemy_ais.get(enemy.combat_id)
            if ai is not None and enemy.is_alive:
                move = ai.current_move
                if move.intents:
                    intent = move.intents[0]
                    for j, it in enumerate(INTENT_TYPES):
                        if intent.intent_type == it:
                            obs[idx + 3 + j] = 1.0
                    obs[idx + 3 + NUM_INTENT_TYPES] = intent.damage / 30.0
                    obs[idx + 3 + NUM_INTENT_TYPES + 1] = intent.hits / 5.0

            # Enemy powers
            obs[idx + 3 + NUM_INTENT_TYPES + 2] = enemy.get_power_amount(PowerId.VULNERABLE) / 10.0
            obs[idx + 3 + NUM_INTENT_TYPES + 3] = enemy.get_power_amount(PowerId.WEAK) / 10.0
            obs[idx + 3 + NUM_INTENT_TYPES + 4] = enemy.get_power_amount(PowerId.STRENGTH) / 10.0
        idx += ENEMY_FEATURES

    return obs


# ---------------------------------------------------------------------------
# Dict-observation components (used by STS2RunEnv + custom feature extractor).
# Each function returns a fresh ``numpy.ndarray`` so callers can drop them
# into a ``gymnasium.spaces.Dict`` observation without sharing buffers.
# ---------------------------------------------------------------------------


def encode_combat_scalar(combat: CombatState) -> np.ndarray:
    """HP/block/energy + tracked player powers, flat float32 of size COMBAT_SCALAR_SIZE."""
    out = np.zeros(COMBAT_SCALAR_SIZE, dtype=np.float32)
    p = combat.player
    out[0] = p.current_hp / p.max_hp if p.max_hp > 0 else 0.0
    out[1] = p.block / 50.0
    out[2] = combat.energy / 10.0
    out[3] = combat.max_energy / 10.0
    for i, pid in enumerate(PLAYER_POWERS):
        out[4 + i] = p.get_power_amount(pid) / 20.0
    return out


def encode_hand_card_ids(combat: CombatState) -> np.ndarray:
    """Integer card IDs per hand slot (0 = empty); int64 of length MAX_HAND_SIZE."""
    out = np.zeros(MAX_HAND_SIZE, dtype=np.int64)
    hand = combat.hand
    for i in range(min(len(hand), MAX_HAND_SIZE)):
        card = hand[i]
        idx = _CARD_ID_TO_IDX.get(card.card_id)
        if idx is not None:
            out[i] = idx + 1  # reserve 0 for "empty"
    return out


def _target_flags(target_type: TargetType, out: np.ndarray, base: int) -> None:
    out[base + 0] = 1.0 if target_type == TargetType.SELF else 0.0
    out[base + 1] = 1.0 if target_type in (TargetType.ANY_ENEMY, TargetType.RANDOM_ENEMY) else 0.0
    out[base + 2] = 1.0 if target_type == TargetType.ALL_ENEMIES else 0.0
    out[base + 3] = 1.0 if target_type in (TargetType.ANY_ALLY, TargetType.ALL_ALLIES) else 0.0
    out[base + 4] = 1.0 if target_type == TargetType.NONE else 0.0


def encode_hand_card_features(combat: CombatState) -> np.ndarray:
    """Per-slot continuous/flag features; shape (MAX_HAND_SIZE, HAND_CARD_FEATURES)."""
    out = np.zeros((MAX_HAND_SIZE, HAND_CARD_FEATURES), dtype=np.float32)
    hand = combat.hand
    owner = combat.primary_player
    for i in range(min(len(hand), MAX_HAND_SIZE)):
        card = hand[i]
        out[i, 0] = max(0, card.cost) / 5.0
        out[i, 1] = (card.base_damage or 0) / 50.0
        out[i, 2] = (card.base_block or 0) / 50.0
        out[i, 3] = 1.0 if card.upgraded else 0.0
        ct = card.card_type
        out[i, 4] = 1.0 if ct == CardType.ATTACK else 0.0
        out[i, 5] = 1.0 if ct == CardType.SKILL else 0.0
        out[i, 6] = 1.0 if ct == CardType.POWER else 0.0
        out[i, 7] = 1.0 if ct == CardType.STATUS else 0.0
        out[i, 8] = 1.0 if ct == CardType.CURSE else 0.0
        out[i, 9] = 1.0 if card.exhausts else 0.0
        out[i, 10] = 1.0 if card.is_ethereal else 0.0
        out[i, 11] = 1.0 if card.is_retain else 0.0
        out[i, 12] = 1.0 if card.has_energy_cost_x else 0.0
        _target_flags(card.target_type_for(owner), out[i], base=13)
    return out


def encode_pile_summary(combat: CombatState) -> np.ndarray:
    """draw/discard/exhaust sizes (and 3 reserved zeros for bridge parity)."""
    out = np.zeros(PILE_FEATURES, dtype=np.float32)
    out[0] = len(combat.draw_pile) / 20.0
    out[1] = len(combat.discard_pile) / 20.0
    out[2] = len(combat.exhaust_pile) / 20.0
    return out


# ---------------------------------------------------------------------------
# Optional pile-contents obs (per-card counts in each pile)
# ---------------------------------------------------------------------------

# Normalization: each pile rarely has > 8 copies of any single card.
PILE_CONTENTS_NORMALIZER = 8.0


def encode_pile_contents(combat: CombatState) -> np.ndarray:
    """Per-card normalized count in each of the 3 piles.

    Shape: ``(3, NUM_CARD_IDS)`` -- rows are [draw, discard, exhaust].
    Allows the policy to reason about card cycling: "Bash is in discard,
    so I probably won't draw it next turn unless the draw pile is small."
    """
    out = np.zeros((3, NUM_CARD_IDS), dtype=np.float32)
    for card in combat.draw_pile:
        idx = _CARD_ID_TO_IDX.get(card.card_id)
        if idx is not None:
            out[0, idx] += 1.0 / PILE_CONTENTS_NORMALIZER
    for card in combat.discard_pile:
        idx = _CARD_ID_TO_IDX.get(card.card_id)
        if idx is not None:
            out[1, idx] += 1.0 / PILE_CONTENTS_NORMALIZER
    for card in combat.exhaust_pile:
        idx = _CARD_ID_TO_IDX.get(card.card_id)
        if idx is not None:
            out[2, idx] += 1.0 / PILE_CONTENTS_NORMALIZER
    np.clip(out, 0.0, 1.0, out=out)
    return out


def encode_enemy_features(combat: CombatState) -> np.ndarray:
    """Per-enemy features; shape (MAX_ENEMIES, ENEMY_FEATURES)."""
    out = np.zeros((MAX_ENEMIES, ENEMY_FEATURES), dtype=np.float32)
    for i in range(min(len(combat.enemies), MAX_ENEMIES)):
        enemy = combat.enemies[i]
        out[i, 0] = 1.0 if enemy.is_alive else 0.0
        out[i, 1] = enemy.current_hp / enemy.max_hp if enemy.max_hp > 0 else 0.0
        out[i, 2] = enemy.block / 50.0

        ai = combat.enemy_ais.get(enemy.combat_id)
        if ai is not None and enemy.is_alive:
            move = ai.current_move
            if move.intents:
                intent = move.intents[0]
                for j, it in enumerate(INTENT_TYPES):
                    if intent.intent_type == it:
                        out[i, 3 + j] = 1.0
                out[i, 3 + NUM_INTENT_TYPES] = intent.damage / 30.0
                out[i, 3 + NUM_INTENT_TYPES + 1] = intent.hits / 5.0

        out[i, 3 + NUM_INTENT_TYPES + 2] = enemy.get_power_amount(PowerId.VULNERABLE) / 10.0
        out[i, 3 + NUM_INTENT_TYPES + 3] = enemy.get_power_amount(PowerId.WEAK) / 10.0
        out[i, 3 + NUM_INTENT_TYPES + 4] = enemy.get_power_amount(PowerId.STRENGTH) / 10.0
    return out


# ---------------------------------------------------------------------------
# Optional richer enemy obs (multi-intent + extended power list)
# ---------------------------------------------------------------------------

# Up to how many intents per turn to encode (some bosses chain 2-3 intents).
MAX_INTENTS_PER_MOVE = 3
# Features per intent: 5 type-one-hot + damage + hits = 7
INTENT_BLOCK_SIZE = NUM_INTENT_TYPES + 2

# Additional enemy powers beyond Vuln/Weak/Strength (already in base obs).
EXTRA_ENEMY_POWERS = [
    PowerId.FRAIL,
    PowerId.ARTIFACT,
    PowerId.RITUAL,        # Cultist 류 — 매 턴 Strength 누적
    PowerId.VIGOR,         # 다음 공격 +N (Akabeko, Rage 등)
    PowerId.SLOW,          # Time Eater 류
    PowerId.PLATING,       # 매 턴 block
    PowerId.METALLICIZE,   # 매 턴 block (Defect 패시브)
    PowerId.ENRAGE,        # 공격 시 Strength 획득
    PowerId.THORNS,        # 받은 공격에 반사 damage
    PowerId.INTANGIBLE,    # 받는 모든 데미지 1로
]
NUM_EXTRA_ENEMY_POWERS = len(EXTRA_ENEMY_POWERS)

# Rich enemy block: (MAX_INTENTS x INTENT_BLOCK_SIZE) + extra_powers
ENEMY_RICH_FEATURES = MAX_INTENTS_PER_MOVE * INTENT_BLOCK_SIZE + NUM_EXTRA_ENEMY_POWERS


FUTURE_INTENT_LOOKAHEAD = 3  # number of future turns to encode


def _resolve_branches_to_moves(state, ai, visited=None):
    """Return all MoveStates reachable from *state*, skipping through branches.

    For a MoveState the result is ``[state]``. For ``RandomBranchState`` /
    ``ConditionalBranchState`` we recursively resolve every branch's target
    and concatenate the moves -- this is what the state machine itself does
    via ``_resolve_to_move`` when actually advancing.

    ``visited`` breaks cycles (monsters can have branches that route back
    through other branches before reaching a Move).
    """
    if state is None:
        return []
    if visited is None:
        visited = set()
    sid = getattr(state, "state_id", None)
    if sid is not None and sid in visited:
        return []
    if sid is not None:
        visited.add(sid)
    if getattr(state, "is_move", False):
        return [state]
    branches = getattr(state, "branches", None)
    if not branches:
        return []
    result = []
    for branch in branches:
        # RandomBranchState branches are ``WeightedBranch`` objects with
        # ``.state_id``. ConditionalBranchState branches are
        # ``(condition, state_id)`` tuples.
        if isinstance(branch, tuple) and len(branch) == 2:
            target_id = branch[1]
        else:
            target_id = getattr(branch, "state_id", None)
        if target_id is None:
            continue
        target = ai.states.get(target_id)
        if target is not None:
            result.extend(_resolve_branches_to_moves(target, ai, visited))
    return result


def encode_future_intents(combat: CombatState) -> np.ndarray:
    """Per-enemy lookahead of upcoming intent types.

    For each living enemy, walk its MonsterAI state machine forward
    ``FUTURE_INTENT_LOOKAHEAD`` turns and multi-hot encode the intent
    types each upcoming move will play. Lets the agent see
    "boss is going to buff next turn, then big-attack the turn after"
    -- core STS routing info that pure observation of *this* turn's
    intent doesn't expose.

    Almost every Act 1 monster uses a ``RandomBranchState`` to pick the
    next move (JAB -> RAND -> {whirlwind, piercing_gaze} -> JAB ...).
    We skip through branch states via ``_resolve_branches_to_moves`` and
    encode the **union** of every reachable MoveState's intents into that
    turn's slot, so position ``t=0`` always reflects "what could actually
    happen next" rather than the empty intents of an intermediate branch
    state. To continue walking past a branch we arbitrarily pick the
    first reachable move as the representative; the per-turn union at
    each slot captures the real uncertainty.

    Shape: ``(MAX_ENEMIES, FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES)``.
    """
    out = np.zeros(
        (MAX_ENEMIES, FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES),
        dtype=np.float32,
    )
    if combat is None:
        return out
    for ei, enemy in enumerate(combat.enemies[:MAX_ENEMIES]):
        if not enemy.is_alive:
            continue
        ai = combat.enemy_ais.get(enemy.combat_id)
        if ai is None:
            continue
        # ai.current_move is always a MoveState (asserted by the property).
        state = ai.current_move
        for t in range(FUTURE_INTENT_LOOKAHEAD):
            follow = getattr(state, "follow_up_id", None)
            if follow is None:
                break
            next_state = ai.states.get(follow)
            if next_state is None:
                break
            possible_moves = _resolve_branches_to_moves(next_state, ai)
            if not possible_moves:
                break
            for move in possible_moves:
                for intent in getattr(move, "intents", []) or []:
                    if intent.intent_type in INTENT_TYPES:
                        idx = INTENT_TYPES.index(intent.intent_type)
                        out[ei, t, idx] = 1.0
            # Advance via a representative move for the next iteration.
            state = possible_moves[0]
    return out


def encode_enemy_rich_features(combat: CombatState) -> np.ndarray:
    """Optional richer enemy obs: all current-turn intents + extended powers.

    Shape: ``(MAX_ENEMIES, ENEMY_RICH_FEATURES)``.
    Layout per row:
      [0 .. MAX_INTENTS_PER_MOVE * INTENT_BLOCK_SIZE):
          For each of up to 3 intents in the enemy's current move:
            - 5-way type one-hot (ATTACK / MULTI_ATTACK / DEFEND / BUFF / DEBUFF)
            - damage / 30.0
            - hits / 5.0
      [last NUM_EXTRA_ENEMY_POWERS slots]:
          Frail, Artifact, Ritual, Vigor, Slow, Plating, Metallicize,
          Enrage, Thorns, Intangible -- each amount / 10.0.
    """
    out = np.zeros((MAX_ENEMIES, ENEMY_RICH_FEATURES), dtype=np.float32)
    extra_power_offset = MAX_INTENTS_PER_MOVE * INTENT_BLOCK_SIZE
    for i in range(min(len(combat.enemies), MAX_ENEMIES)):
        enemy = combat.enemies[i]
        if not enemy.is_alive:
            continue
        ai = combat.enemy_ais.get(enemy.combat_id)
        if ai is not None:
            move = ai.current_move
            for k, intent in enumerate(move.intents[:MAX_INTENTS_PER_MOVE]):
                base = k * INTENT_BLOCK_SIZE
                for j, it in enumerate(INTENT_TYPES):
                    if intent.intent_type == it:
                        out[i, base + j] = 1.0
                out[i, base + NUM_INTENT_TYPES] = intent.damage / 30.0
                out[i, base + NUM_INTENT_TYPES + 1] = intent.hits / 5.0
        # Extra powers
        for j, pid in enumerate(EXTRA_ENEMY_POWERS):
            out[i, extra_power_offset + j] = enemy.get_power_amount(pid) / 10.0
    return out
