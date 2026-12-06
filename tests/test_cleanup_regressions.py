"""Regression tests for full-run environment bugs fixed in the 2026-12 cleanup."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sts2_env.heuristic_bot as heuristic_bot
from sts2_env.cards.factory import create_card
from sts2_env.core import enums
from sts2_env.core.constants import POTION_ACTION_START, POTION_TARGET_OPTIONS
from sts2_env.core.enums import CardId
from sts2_env.gym_env.action_space import action_to_card_and_target
from sts2_env.gym_env.run_env import (
    STS2RunEnv,
    _CARD_RWD_START,
    _COMBAT_START,
    _EVENT_SIZE,
    _EVENT_START,
)
from sts2_env.potions.base import create_potion
from sts2_env.run.run_manager import RunManager


def _env_in_first_combat(seed: int = 42) -> tuple[STS2RunEnv, dict]:
    env = STS2RunEnv(character_id="Ironclad", ascension_level=0, enable_neow=False)
    _, info = env.reset(seed=seed)
    # Slot 0: an all-enemies damage potion, carried into the first combat.
    assert env._mgr.run_state.player.add_potion(create_potion("ExplosiveAmpoule"))
    while info["phase"] != RunManager.PHASE_COMBAT:
        first_valid = int(np.flatnonzero(info["action_mask"])[0])
        _, _, terminated, truncated, info = env.step(first_valid)
        assert not (terminated or truncated)
    return env, info


def test_potion_that_kills_last_enemy_ends_combat():
    """A lethal potion must resolve the combat, not leave the run stuck in COMBAT."""
    env, info = _env_in_first_combat()
    combat = env._mgr.get_combat_state()
    for enemy in combat.enemies:
        enemy.current_hp = 1
        enemy.block = 0

    use_potion_slot0 = _COMBAT_START + POTION_ACTION_START + 0 * POTION_TARGET_OPTIONS
    assert env.action_masks()[use_potion_slot0]
    _, _, terminated, truncated, info = env.step(use_potion_slot0)

    assert combat.is_over and combat.player_won
    assert not (terminated or truncated)
    assert info["phase"] != RunManager.PHASE_COMBAT


def _actions(env: STS2RunEnv, name: str) -> list[dict]:
    return [a for a in env._mgr.get_available_actions() if a.get("action") == name]


def _env_at_card_bundle_reward() -> STS2RunEnv | None:
    """Reach a card-bundle choice (Scroll Boxes) through a Neow option."""
    for seed in range(60):
        for option in range(_EVENT_SIZE):
            env = STS2RunEnv(character_id="Ironclad", ascension_level=0, enable_neow=True)
            _, info = env.reset(seed=seed)
            if not info["action_mask"][_EVENT_START + option]:
                continue
            env.step(_EVENT_START + option)
            for _ in range(3):  # collect the Neow relic(s)
                if not _actions(env, "pick_relic_reward"):
                    break
                env.step(_CARD_RWD_START)
            if _actions(env, "pick_card_bundle"):
                return env
    return None


def test_card_bundle_reward_can_be_picked():
    """Bundle rewards are not skippable; the env must offer the bundles, not a skip."""
    env = _env_at_card_bundle_reward()
    if env is None:
        pytest.skip("no Neow option offered a card bundle reward")
    bundles = _actions(env, "pick_card_bundle")
    deck_before = len(env._mgr.run_state.player.deck)

    mask = env.action_masks()
    assert all(mask[_CARD_RWD_START + i] for i in range(len(bundles)))
    assert not mask[_CARD_RWD_START + 3]

    env.step(_CARD_RWD_START + 1)

    assert len(env._mgr.run_state.player.deck) == deck_before + len(bundles[1]["card_ids"])
    assert not _actions(env, "pick_card_bundle")


# ---------------------------------------------------------------------------
# Heuristic bot
# ---------------------------------------------------------------------------

def test_bot_id_strings_exist_in_the_simulator():
    """A misspelled id never matches, so the rule behind it is silently dead."""
    known = {"HEAL", "SMITH"}  # rest-site option ids are plain strings
    for obj in vars(enums).values():
        known.update(getattr(obj, "__members__", ()))
    source = Path(heuristic_bot.__file__).read_text(encoding="utf-8")
    literals = {
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", node.value)
    }
    assert sorted(literals - known) == []


def _bot_hand_choice(hand_ids: list[CardId], hp: int) -> int | None:
    """Hand index the lookahead bot plays (None = end turn) from a fixed hand."""
    env, _ = _env_in_first_combat()
    combat = env._mgr.get_combat_state()
    combat.hand[:] = [create_card(card_id) for card_id in hand_ids]
    for slot in range(len(combat.potions)):
        combat.potions[slot] = None
    combat.player.current_hp = hp
    env._mgr.run_state.player.current_hp = hp
    action = heuristic_bot.HeuristicBot(use_lookahead=True).select(env)
    return action_to_card_and_target(action - _COMBAT_START)[0]


def test_bot_does_not_play_offering_at_low_hp():
    # Offering costs 6 HP; at 5 HP it ends the run.
    assert _bot_hand_choice([CardId.OFFERING, CardId.STRIKE_IRONCLAD], hp=5) != 0


def test_lookahead_does_not_reward_an_action_that_kills_the_player():
    # Breakthrough costs 1 HP; at 1 HP it ends the run.
    assert _bot_hand_choice([CardId.BREAKTHROUGH, CardId.STRIKE_IRONCLAD], hp=1) != 0


def test_bot_takes_an_offered_potion_even_with_a_big_deck():
    # The "skip when the deck is big" rule is about card rewards, not potions.
    player = SimpleNamespace(deck=[None] * 20, potions=[None, None, None])
    mgr = SimpleNamespace(
        get_available_actions=lambda: [{"action": "skip_potion"}, {"action": "pick_potion"}],
        run_state=SimpleNamespace(player=player),
    )
    env = SimpleNamespace(_mgr=mgr)
    bot = heuristic_bot.HeuristicBot()
    pick = bot._score_card_reward(env, _CARD_RWD_START)
    skip = bot._score_card_reward(env, _CARD_RWD_START + 3)
    assert pick > skip


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def test_ranwid_the_elder_can_grant_deferred_relic_rewards():
    from sts2_env.events.act2 import RanwidTheElder

    run_state = RunManager(seed=1, character_id="Ironclad").run_state
    run_state.defer_followup_rewards = True
    run_state.player.gold = 200

    result = RanwidTheElder().choose(run_state, "gold")

    assert result.finished
    assert len(result.rewards["reward_objects"]) == 1
