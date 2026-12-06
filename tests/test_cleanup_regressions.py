"""Regression tests for full-run environment bugs fixed in the 2026-12 cleanup."""

import numpy as np

from sts2_env.core.constants import POTION_ACTION_START, POTION_TARGET_OPTIONS
from sts2_env.gym_env.run_env import STS2RunEnv, _COMBAT_START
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
