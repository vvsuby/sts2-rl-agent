"""Tests for the STS2 full-run Gymnasium environment.

Covers reset validity, random episode completion, action mask
correctness per phase, multi-episode stress testing, and
observation invariants.
"""

import pytest
import numpy as np

import gymnasium

from sts2_env.cards.factory import create_card
from sts2_env.cards.ironclad import create_ironclad_starter_deck
from sts2_env.cards.ironclad_basic import make_strike_ironclad
from sts2_env.core.combat import CombatState
from sts2_env.core.enums import CardId, CardRarity
from sts2_env.core.rng import Rng
from sts2_env.gym_env.run_env import (
    STS2RunEnv,
    DEFAULT_MAX_STEPS,
    REWARD_TIMEOUT,
    RUN_OBS_SIZE,
    TOTAL_ACTIONS,
    NUM_PHASES,
    _COMBAT_START,
    _COMBAT_SIZE,
    _MAP_START,
    _MAP_SIZE,
    _CARD_RWD_START,
    _CARD_RWD_SIZE,
    _CARD_RWD_EXTRA_START,
    _CARD_RWD_REROLL,
    _REST_START,
    _REST_SIZE,
    _SHOP_START,
    _SHOP_SIZE,
    _EVENT_START,
    _EVENT_SIZE,
    _TREASURE_START,
    _TREASURE_SIZE,
    _PLAYER_SELECT_START,
    _PLAYER_SELECT_SIZE,
    _BOSS_RELIC_START,
    _BOSS_RELIC_SIZE,
)
from sts2_env.cards.regent import make_gather_light
from sts2_env.monsters.act1_weak import create_shrinker_beetle
from sts2_env.run.run_manager import RunManager
from sts2_env.run.run_state import PlayerState
from sts2_env.run.shop import ShopInventory


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env():
    """Fresh run environment.

    Tests in this fixture skip the Neow blessing event so the run starts
    directly at the first map choice, matching the legacy assumptions in
    the existing test suite. Neow-specific behavior is exercised in its
    own ``TestNeowEvent`` class below.
    """
    return STS2RunEnv(
        character_id="Ironclad",
        ascension_level=0,
        max_steps=DEFAULT_MAX_STEPS,
        enable_neow=False,
    )


@pytest.fixture
def seeded_env(env):
    """Environment that has been reset with a fixed seed."""
    env.reset(seed=42)
    return env


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RUN_ENV_TEST_RNG_OFFSET = 1000
RUN_ENV_REWARD_TEST_RNG_OFFSET = 2000


def _run_random_episode(env, seed, max_steps=DEFAULT_MAX_STEPS):
    """Run a single episode with random valid actions.

    Returns (completed: bool, steps: int, cumulative_reward: float, info: dict).
    """
    obs, info = env.reset(seed=seed)
    rng = np.random.RandomState(seed)
    done = False
    steps = 0
    cumulative_reward = 0.0
    while not done and steps < max_steps:
        mask = info["action_mask"]
        valid = np.where(mask == 1)[0]
        assert len(valid) > 0, (
            f"No valid actions at seed={seed}, step={steps}, "
            f"phase={info.get('phase', '?')}"
        )
        action = int(rng.choice(valid))
        obs, reward, terminated, truncated, info = env.step(action)
        cumulative_reward += reward
        done = terminated or truncated
        steps += 1
    return done, steps, cumulative_reward, info


def _get_phase(env):
    """Return the current RunManager phase string."""
    if env._mgr is not None:
        return env._mgr.phase
    return None


# ---------------------------------------------------------------------------
# Test: reset returns valid observation
# ---------------------------------------------------------------------------

class TestResetReturnsValidObs:
    def test_reset_returns_tuple_of_two(self, env):
        result = env.reset(seed=42)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_reset_obs_is_dict(self, env):
        obs, info = env.reset(seed=42)
        assert isinstance(obs, dict)
        # All declared sub-spaces must be present.
        assert set(obs.keys()) == set(env.observation_space.spaces.keys())

    def test_reset_obs_dtypes(self, env):
        obs, _ = env.reset(seed=42)
        for key, sub_space in env.observation_space.spaces.items():
            assert obs[key].dtype == sub_space.dtype, (
                f"{key}: expected {sub_space.dtype}, got {obs[key].dtype}"
            )

    def test_reset_obs_finite(self, env):
        obs, _ = env.reset(seed=42)
        for key, arr in obs.items():
            if np.issubdtype(arr.dtype, np.floating):
                assert np.all(np.isfinite(arr)), f"{key} contains NaN or inf"

    def test_reset_obs_in_bounds(self, env):
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs), (
            "Observation does not lie within observation_space"
        )

    def test_reset_info_contains_action_mask(self, env):
        _, info = env.reset(seed=42)
        assert "action_mask" in info

    def test_reset_info_mask_shape(self, env):
        _, info = env.reset(seed=42)
        mask = info["action_mask"]
        assert mask.shape == (TOTAL_ACTIONS,)

    def test_reset_info_mask_dtype(self, env):
        _, info = env.reset(seed=42)
        assert info["action_mask"].dtype == np.int8

    def test_reset_starts_at_map_choice(self, env):
        env.reset(seed=42)
        assert _get_phase(env) == RunManager.PHASE_MAP_CHOICE

    def test_reset_deterministic_same_seed(self, env):
        obs1, _ = env.reset(seed=123)
        obs2, _ = env.reset(seed=123)
        for key in obs1:
            np.testing.assert_array_equal(obs1[key], obs2[key])

    def test_reset_different_seed_differs(self, env):
        """After one step, observations from different seeds should diverge.

        At reset the obs may be identical because the initial game state
        (HP, gold, deck) is the same for the same character.  After one
        map step the combat setup differs, producing different obs.
        """
        obs1, info1 = env.reset(seed=1)
        m1 = info1["action_mask"]
        obs1b, _, _, _, _ = env.step(int(np.where(m1 == 1)[0][0]))

        obs2, info2 = env.reset(seed=999)
        m2 = info2["action_mask"]
        obs2b, _, _, _, _ = env.step(int(np.where(m2 == 1)[0][0]))

        assert any(
            not np.array_equal(obs1b[key], obs2b[key]) for key in obs1b
        ), "All Dict components identical across different seeds after one step"

    def test_reset_info_has_debug_keys(self, env):
        _, info = env.reset(seed=42)
        for key in ("phase", "act", "floor", "hp", "max_hp", "gold",
                     "deck_size", "relics", "step"):
            assert key in info, f"Missing info key: {key}"


# ---------------------------------------------------------------------------
# Test: random agent can complete episodes
# ---------------------------------------------------------------------------

class TestRandomAgentCompletesEpisodes:
    def test_single_episode_completes(self, env):
        done, steps, reward, info = _run_random_episode(env, seed=42)
        assert done, "Episode did not complete within max steps"

    def test_episode_has_nonzero_terminal_reward(self, env):
        done, steps, reward, info = _run_random_episode(env, seed=42)
        assert done
        # Should be +1 (win) or -1 (death)
        assert reward != 0.0

    def test_multiple_seeds_complete(self, env):
        for seed in range(10):
            done, steps, reward, info = _run_random_episode(env, seed=seed)
            assert done, f"Episode with seed={seed} did not complete"

    def test_episode_step_outputs_valid(self, env):
        """Step outputs should have correct types/shapes throughout."""
        obs, info = env.reset(seed=42)
        rng = np.random.RandomState(42)
        done = False
        steps = 0
        space_keys = set(env.observation_space.spaces.keys())
        while not done and steps < DEFAULT_MAX_STEPS:
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            assert isinstance(obs, dict)
            assert set(obs.keys()) == space_keys
            assert isinstance(reward, float)
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            assert "action_mask" in info
            done = terminated or truncated
            steps += 1


# ---------------------------------------------------------------------------
# Test: action masks are correct per phase
# ---------------------------------------------------------------------------

class TestActionMasksPerPhase:
    def test_map_choice_mask_in_range(self, seeded_env):
        """After reset, phase is MAP_CHOICE; mask should only have
        bits set in the MAP range."""
        mask = seeded_env.action_masks()
        # Bits outside MAP range should all be 0
        before = mask[:_MAP_START]
        after = mask[_MAP_START + _MAP_SIZE:]
        assert np.sum(before) == 0, "Non-zero mask bits before MAP range"
        assert np.sum(after) == 0, "Non-zero mask bits after MAP range"
        # At least one MAP action should be valid
        assert np.sum(mask[_MAP_START: _MAP_START + _MAP_SIZE]) >= 1

    def test_combat_mask_in_range(self, env):
        """When in combat, mask should be within COMBAT range."""
        obs, info = env.reset(seed=42)
        mask = info["action_mask"]
        valid = np.where(mask == 1)[0]
        obs, reward, terminated, truncated, info = env.step(int(valid[0]))

        if _get_phase(env) == RunManager.PHASE_COMBAT:
            mask = info["action_mask"]
            before = mask[:_COMBAT_START]
            after = mask[_COMBAT_START + _COMBAT_SIZE:]
            assert np.sum(before) == 0
            assert np.sum(after) == 0
            assert np.sum(mask[_COMBAT_START: _COMBAT_START + _COMBAT_SIZE]) >= 1

    def test_mask_always_has_valid_action(self, env):
        """At every step, the mask should have at least one valid action."""
        obs, info = env.reset(seed=42)
        rng = np.random.RandomState(42)
        for _ in range(200):
            mask = info["action_mask"]
            assert np.sum(mask) >= 1, (
                f"No valid actions in phase {info.get('phase', '?')}"
            )
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

    def test_mask_values_are_binary(self, seeded_env):
        mask = seeded_env.action_masks()
        assert np.all((mask == 0) | (mask == 1))

    def test_mask_matches_info_mask(self, env):
        obs, info = env.reset(seed=42)
        mask_method = env.action_masks()
        mask_info = info["action_mask"]
        np.testing.assert_array_equal(mask_method, mask_info)

    def test_pending_choice_action_zero_confirms_choice(self, env):
        env.reset(seed=42)

        mgr = RunManager(seed=1, character_id="Ironclad", start_with_neow=False)
        mgr._phase = RunManager.PHASE_COMBAT
        combat = CombatState(
            player_hp=80,
            player_max_hp=80,
            deck=create_ironclad_starter_deck(),
            rng_seed=7,
            character_id="Ironclad",
        )
        creature, ai = create_shrinker_beetle(Rng(7))
        combat.add_enemy(creature, ai)
        strike = make_strike_ironclad()
        combat.hand = [create_card(CardId.PURITY), strike]
        combat.energy = 1
        mgr._combat = combat
        env._mgr = mgr

        assert combat.play_card(0)
        assert combat.pending_choice is not None

        env._step_combat(_COMBAT_START)

        assert combat.pending_choice is None
        assert strike in combat.hand

    def test_run_level_shop_deck_choice_uses_choice_slots_instead_of_shop_slots(self, env):
        env.reset(seed=42)

        mgr = RunManager(seed=804, character_id="Ironclad", start_with_neow=False)
        mgr._phase = RunManager.PHASE_SHOP
        mgr.run_state.player.gold = 999
        starting_deck = len(mgr.run_state.player.deck)
        mgr._shop_inventory = ShopInventory(removal_cost=75)
        mgr._do_shop_action({"action": "remove_card"})
        env._mgr = mgr

        mask = env.action_masks()
        assert mask[_COMBAT_START + 1] == 1
        assert mask[_SHOP_START] == 0

        obs, reward, terminated, truncated, info = env.step(_COMBAT_START + 1)

        assert not terminated
        assert not truncated
        assert mgr.phase == RunManager.PHASE_SHOP
        assert len(mgr.run_state.player.deck) == starting_deck - 1
        assert mgr._shop_inventory is not None
        assert mgr._shop_inventory.removal_cost == 100

    def test_run_level_multi_choice_in_map_phase_uses_choose_then_confirm(self, env):
        env.reset(seed=42)

        mgr = RunManager(seed=805, character_id="Ironclad", start_with_neow=False)
        assert mgr.run_state.player.obtain_relic("BEAUTIFUL_BRACELET")
        env._mgr = mgr

        mask = env.action_masks()
        assert mask[_COMBAT_START] == 0
        assert mask[_COMBAT_START + 1] == 1
        assert np.sum(mask[_MAP_START:_MAP_START + _MAP_SIZE]) == 0

        env.step(_COMBAT_START + 1)
        env.step(_COMBAT_START + 2)
        env.step(_COMBAT_START + 3)
        obs, reward, terminated, truncated, info = env.step(_COMBAT_START)

        assert not terminated
        assert not truncated
        assert mgr.phase == RunManager.PHASE_MAP_CHOICE
        assert mgr.run_state.pending_choice is None
        assert sum(1 for card in mgr.run_state.player.deck if card.has_enchantment("Swift")) == 3

    def test_card_reward_mask(self, env):
        """Force into CARD_REWARD phase and verify mask."""
        obs, info = env.reset(seed=42)
        rng = np.random.RandomState(42)
        for _ in range(500):
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
            if _get_phase(env) == RunManager.PHASE_CARD_REWARD:
                mask = info["action_mask"]
                # Skip action (index 69) should be valid
                assert mask[_CARD_RWD_START + 3] == 1, "Skip should be valid in CARD_REWARD"
                # At least skip + 1 card
                assert np.sum(mask[_CARD_RWD_START: _CARD_RWD_START + _CARD_RWD_SIZE]) >= 2
                return
        pytest.skip("CARD_REWARD phase not reached with this seed")

    def test_card_reward_reroll_mask_and_step(self, env):
        env.reset(seed=42)
        mgr = RunManager(seed=401, character_id="Ironclad", start_with_neow=False)
        mgr.run_state.player.obtain_relic("DRIFTWOOD")
        mgr._enter_card_reward(context="regular")
        env._mgr = mgr

        before = [card.card_id.name for card in mgr._offered_cards]
        mask = env.action_masks()

        assert mask[_CARD_RWD_REROLL] == 1

        env._step_card_reward(_CARD_RWD_REROLL)
        after = [card.card_id.name for card in mgr._offered_cards]
        assert before != after

    def test_card_reward_mask_exposes_extra_slots_for_five_card_rewards(self, env):
        from sts2_env.run.reward_objects import CardReward

        env.reset(seed=42)
        mgr = RunManager(seed=402, character_id="Ironclad", start_with_neow=False)
        mgr._phase = RunManager.PHASE_CARD_REWARD
        reward = CardReward(
            mgr.run_state.player.player_id,
            forced_rarities=(
                CardRarity.COMMON,
                CardRarity.COMMON,
                CardRarity.UNCOMMON,
                CardRarity.UNCOMMON,
                CardRarity.RARE,
            ),
        )
        mgr._current_reward = reward
        reward.populate(mgr.run_state, None)
        mgr._prime_next_card_reward()
        env._mgr = mgr

        mask = env.action_masks()
        assert mask[_CARD_RWD_START + 0] == 1
        assert mask[_CARD_RWD_START + 1] == 1
        assert mask[_CARD_RWD_START + 2] == 1
        assert mask[_CARD_RWD_EXTRA_START + 0] == 1
        assert mask[_CARD_RWD_EXTRA_START + 1] == 1

    def test_multiplayer_combat_mask_exposes_player_select_actions(self, env):
        env.reset(seed=42)
        mgr = RunManager(seed=4, character_id="Ironclad", start_with_neow=False)
        mgr._phase = RunManager.PHASE_COMBAT
        combat = CombatState(
            player_hp=80,
            player_max_hp=80,
            deck=create_ironclad_starter_deck(),
            rng_seed=21,
            character_id="Ironclad",
        )
        creature, ai = create_shrinker_beetle(Rng(21))
        combat.add_enemy(creature, ai)
        ally_state = PlayerState(player_id=2, character_id="Regent", max_hp=60, current_hp=60)
        ally = combat.add_ally_player(ally_state)
        ally_combat_state = combat.combat_player_state_for(ally)
        assert ally_combat_state is not None
        card = make_gather_light()
        card.owner = ally
        ally_combat_state.hand = [card]
        ally_combat_state.zone_map["hand"] = ally_combat_state.hand
        ally_combat_state.energy = 1
        mgr._combat = combat
        env._mgr = mgr

        mask = env.action_masks()
        assert np.sum(mask[_PLAYER_SELECT_START:_PLAYER_SELECT_START + _PLAYER_SELECT_SIZE]) >= 2

    def test_rest_site_mask(self, env):
        """Force into REST_SITE phase and verify mask."""
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed)
            for _ in range(500):
                mask = info["action_mask"]
                valid = np.where(mask == 1)[0]
                if len(valid) == 0:
                    break
                action = int(rng.choice(valid))
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
                if _get_phase(env) == RunManager.PHASE_REST_SITE:
                    mask = info["action_mask"]
                    assert np.sum(mask[_REST_START: _REST_START + _REST_SIZE]) >= 1
                    return
        pytest.skip("No rest site encountered in tested seeds")

    def test_shop_mask(self, env):
        """Force into SHOP phase and verify leave is always valid."""
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed)
            for _ in range(500):
                mask = info["action_mask"]
                valid = np.where(mask == 1)[0]
                if len(valid) == 0:
                    break
                action = int(rng.choice(valid))
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
                if _get_phase(env) == RunManager.PHASE_SHOP:
                    mask = info["action_mask"]
                    assert mask[_SHOP_START] == 1, "Leave should be valid in SHOP"
                    return
        pytest.skip("No shop encountered in tested seeds")

    def test_event_mask(self, env):
        """Force into EVENT phase and verify at least one action valid."""
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed)
            for _ in range(500):
                mask = info["action_mask"]
                valid = np.where(mask == 1)[0]
                if len(valid) == 0:
                    break
                action = int(rng.choice(valid))
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
                if _get_phase(env) == RunManager.PHASE_EVENT:
                    mask = info["action_mask"]
                    assert np.sum(mask[_EVENT_START: _EVENT_START + _EVENT_SIZE]) >= 1
                    return
        pytest.skip("No event encountered in tested seeds")

    def test_treasure_mask(self, env):
        """Force into TREASURE phase and verify mask."""
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed)
            for _ in range(500):
                mask = info["action_mask"]
                valid = np.where(mask == 1)[0]
                if len(valid) == 0:
                    break
                action = int(rng.choice(valid))
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
                if _get_phase(env) == RunManager.PHASE_TREASURE:
                    mask = info["action_mask"]
                    assert mask[_TREASURE_START] == 1
                    return
        pytest.skip("No treasure encountered in tested seeds")


# ---------------------------------------------------------------------------
# Test: 50 random episodes complete without errors
# ---------------------------------------------------------------------------

class TestStress50Episodes:
    def test_50_random_episodes_no_errors(self, env):
        """Run 50 episodes with random valid actions; none should crash."""
        completed = 0
        for seed in range(50):
            done, steps, reward, info = _run_random_episode(env, seed=seed)
            assert done, f"Episode seed={seed} did not terminate"
            completed += 1
        assert completed == 50

    def test_50_episodes_obs_always_valid(self):
        """Observations remain in-bounds throughout all 50 episodes."""
        env = STS2RunEnv(character_id="Ironclad", ascension_level=0)

        for seed in range(50):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed + RUN_ENV_TEST_RNG_OFFSET)
            done = False
            steps = 0
            while not done and steps < DEFAULT_MAX_STEPS:
                for key, arr in obs.items():
                    if np.issubdtype(arr.dtype, np.floating):
                        assert np.all(np.isfinite(arr)), (
                            f"NaN/inf in {key} at seed={seed}, step={steps}"
                        )
                assert env.observation_space.contains(obs), (
                    f"Obs out of space at seed={seed}, step={steps}"
                )

                mask = info["action_mask"]
                valid = np.where(mask == 1)[0]
                action = int(rng.choice(valid))
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                steps += 1

    def test_50_episodes_return_float_rewards(self):
        """Every reward returned should be a float."""
        env = STS2RunEnv(character_id="Ironclad", ascension_level=0)
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed + RUN_ENV_REWARD_TEST_RNG_OFFSET)
            done = False
            steps = 0
            while not done and steps < DEFAULT_MAX_STEPS:
                mask = info["action_mask"]
                valid = np.where(mask == 1)[0]
                action = int(rng.choice(valid))
                obs, reward, terminated, truncated, info = env.step(action)
                assert isinstance(reward, float), (
                    f"Reward is {type(reward)} at seed={seed}, step={steps}"
                )
                done = terminated or truncated
                steps += 1


# ---------------------------------------------------------------------------
# Test: phase transitions
# ---------------------------------------------------------------------------

class TestPhaseTransitions:
    def test_map_choice_to_room(self, env):
        """Choosing a map node should transition to some room phase."""
        obs, info = env.reset(seed=42)
        mask = info["action_mask"]
        valid = np.where(mask == 1)[0]
        obs, reward, terminated, truncated, info = env.step(int(valid[0]))
        phase = _get_phase(env)
        assert phase in (
            RunManager.PHASE_COMBAT,
            RunManager.PHASE_REST_SITE,
            RunManager.PHASE_SHOP,
            RunManager.PHASE_EVENT,
            RunManager.PHASE_MAP_CHOICE,  # treasure auto-resolves
            RunManager.PHASE_TREASURE,
        )

    def test_phases_cycle_through_run(self, env):
        """Run an episode and check that multiple phases are visited."""
        obs, info = env.reset(seed=42)
        rng = np.random.RandomState(42)
        visited_phases = set()
        done = False
        steps = 0
        while not done and steps < DEFAULT_MAX_STEPS:
            visited_phases.add(info.get("phase", "?"))
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        # Should visit at least MAP_CHOICE and COMBAT
        assert RunManager.PHASE_MAP_CHOICE in visited_phases
        assert RunManager.PHASE_COMBAT in visited_phases


# ---------------------------------------------------------------------------
# Test: observation encoding
# ---------------------------------------------------------------------------

class TestObservationEncoding:
    def test_obs_matches_observation_space(self, seeded_env):
        obs = seeded_env._encode_obs()
        assert seeded_env.observation_space.contains(obs)

    def test_obs_changes_after_step(self, env):
        """Obs should change after taking a step."""
        obs1, info = env.reset(seed=42)
        mask = info["action_mask"]
        valid = np.where(mask == 1)[0]
        obs2, _, _, _, _ = env.step(int(valid[0]))
        assert any(
            not np.array_equal(obs1[key], obs2[key]) for key in obs1
        ), "Observation did not change after a step"

    def test_combat_obs_populated_during_combat(self, env):
        """Combat-related Dict slices should have non-zero values during combat."""
        from sts2_env.gym_env.run_env import (
            OBS_KEY_COMBAT_SCALAR, OBS_KEY_HAND_CARD_IDS,
        )

        obs, info = env.reset(seed=42)
        rng = np.random.RandomState(42)
        for _ in range(200):
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
            if info.get("phase") == RunManager.PHASE_COMBAT:
                assert np.any(obs[OBS_KEY_COMBAT_SCALAR] != 0) or np.any(
                    obs[OBS_KEY_HAND_CARD_IDS] != 0
                ), "All combat slices are zero during combat phase"
                return
        pytest.skip("No combat phase reached")

    def test_run_state_obs_always_present(self, seeded_env):
        """The run_scalar slice (phase one-hot, HP, etc.) should be non-zero."""
        from sts2_env.gym_env.run_env import OBS_KEY_RUN_SCALAR

        obs = seeded_env._encode_obs()
        assert np.any(obs[OBS_KEY_RUN_SCALAR] != 0), "run_scalar slice is all zeros"


# ---------------------------------------------------------------------------
# Test: reward structure
# ---------------------------------------------------------------------------

class TestRewardStructure:
    def test_sparse_reward_at_death(self, env):
        """At death, cumulative reward should be -1."""
        done, steps, reward, info = _run_random_episode(env, seed=42)
        assert done
        # Random agent almost always dies -> reward should be -1
        assert reward == pytest.approx(-1.0) or reward == pytest.approx(1.0)

    def test_mid_run_reward_is_zero(self, env):
        """Before episode ends, individual step rewards should be 0."""
        obs, info = env.reset(seed=42)
        rng = np.random.RandomState(42)
        for _ in range(50):
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
            assert reward == 0.0, f"Non-zero mid-run reward: {reward}"


# ---------------------------------------------------------------------------
# Test: render
# ---------------------------------------------------------------------------

class TestRender:
    def test_ansi_render(self):
        env = STS2RunEnv(character_id="Ironclad", render_mode="ansi")
        env.reset(seed=42)
        rendered = env.render()
        assert isinstance(rendered, str)
        assert "STS2 Run" in rendered

    def test_no_render_mode(self):
        env = STS2RunEnv(character_id="Ironclad", render_mode=None)
        env.reset(seed=42)
        rendered = env.render()
        assert rendered is None


# ---------------------------------------------------------------------------
# Test: multi-character
# ---------------------------------------------------------------------------

class TestMultiCharacter:
    @pytest.mark.parametrize("char_id", ["Ironclad", "Silent", "Defect"])
    def test_character_completes_episode(self, char_id):
        env = STS2RunEnv(character_id=char_id, ascension_level=0, max_steps=DEFAULT_MAX_STEPS)
        done, steps, reward, info = _run_random_episode(env, seed=42)
        assert done, f"{char_id} episode did not complete"


# ---------------------------------------------------------------------------
# Test: relic multi-hot encoding
# ---------------------------------------------------------------------------

class TestRelicMultiHotEncoding:
    def test_encode_relics_basic(self):
        from sts2_env.gym_env.run_env import encode_relics, NUM_RELICS

        v = encode_relics(["BURNING_BLOOD", "AKABEKO"])
        assert v.shape == (NUM_RELICS,)
        assert v.dtype == np.float32
        assert v.sum() == 2.0
        assert ((v == 0.0) | (v == 1.0)).all()

    def test_encode_relics_accepts_camelcase(self):
        from sts2_env.gym_env.run_env import encode_relics

        snake = encode_relics(["BURNING_BLOOD"])
        camel = encode_relics(["BurningBlood"])
        np.testing.assert_array_equal(snake, camel)

    def test_encode_relics_ignores_unknown(self):
        from sts2_env.gym_env.run_env import encode_relics

        v = encode_relics(["BURNING_BLOOD", "NOT_A_REAL_RELIC"])
        assert v.sum() == 1.0

    def test_reset_obs_includes_starter_relic(self):
        from sts2_env.gym_env.run_env import OBS_KEY_RELICS

        env = STS2RunEnv(character_id="Ironclad", ascension_level=0)
        obs, _ = env.reset(seed=42)
        relic_slice = obs[OBS_KEY_RELICS]
        # Ironclad always starts with BurningBlood -> exactly one relic active.
        assert relic_slice.sum() >= 1.0
        # Only 0/1 entries
        assert ((relic_slice == 0.0) | (relic_slice == 1.0)).all()


# ---------------------------------------------------------------------------
# Test: potion slot-wise one-hot encoding
# ---------------------------------------------------------------------------

class TestPotionOneHotEncoding:
    def test_encode_potions_empty(self):
        from sts2_env.gym_env.run_env import encode_potions, POTION_OBS_SIZE

        v = encode_potions([])
        assert v.shape == (POTION_OBS_SIZE,)
        assert v.dtype == np.float32
        assert v.sum() == 0.0

    def test_encode_potions_with_filled_slots(self):
        from sts2_env.gym_env.run_env import (
            encode_potions, NUM_POTIONS, _get_potion_id_to_idx,
        )
        from sts2_env.potions.base import PotionInstance, get_potion_model

        # Get two known potions
        fire = PotionInstance(model=get_potion_model("FirePotion"), slot_index=0)
        block = PotionInstance(model=get_potion_model("BlockPotion"), slot_index=2)
        v = encode_potions([fire, None, block])
        assert v.sum() == 2.0

        lookup = _get_potion_id_to_idx()
        fire_idx = lookup["FirePotion"]
        block_idx = lookup["BlockPotion"]
        # Slot 0 has Fire, slot 2 has Block; slot 1 must be all zeros.
        assert v[0 * NUM_POTIONS + fire_idx] == 1.0
        assert v[1 * NUM_POTIONS: 2 * NUM_POTIONS].sum() == 0.0
        assert v[2 * NUM_POTIONS + block_idx] == 1.0

    def test_encode_potions_ignores_extra_slots(self):
        from sts2_env.gym_env.run_env import encode_potions, POTION_OBS_SIZE
        from sts2_env.core.constants import MAX_POTION_SLOTS
        from sts2_env.potions.base import PotionInstance, get_potion_model

        # MAX_POTION_SLOTS + 5 entries -- only first MAX_POTION_SLOTS are encoded.
        fire = PotionInstance(model=get_potion_model("FirePotion"), slot_index=0)
        overflowing = [fire] * (MAX_POTION_SLOTS + 5)
        v = encode_potions(overflowing)
        assert v.shape == (POTION_OBS_SIZE,)
        assert v.sum() == MAX_POTION_SLOTS  # exactly MAX_POTION_SLOTS entries set


# ---------------------------------------------------------------------------
# Test: max_acts curriculum cap
# ---------------------------------------------------------------------------

class TestMaxActsCurriculum:
    def test_default_max_acts_is_three(self):
        env = STS2RunEnv(character_id="Ironclad", ascension_level=0)
        assert env.max_acts == 3

    def test_max_acts_one_random_episode_caps_in_act_zero(self):
        """With max_acts=1, a random episode never reaches act_index >= 1."""
        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            max_acts=1, max_steps=10_000,
        )
        for seed in range(5):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed + 17)
            done = False
            while not done:
                mask = info["action_mask"]
                action = int(rng.choice(np.where(mask == 1)[0]))
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
            assert env._mgr.run_state.current_act_index == 0, (
                f"seed={seed}: agent advanced past act 0 under max_acts=1"
            )

    def test_max_acts_one_act1_boss_kill_is_full_win(self):
        """Force Act 1 boss defeat and verify is_over + player_won are set."""
        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            max_acts=1,
        )
        env.reset(seed=0)
        mgr = env._mgr
        # Simulate finishing Act 1 by triggering the act-transition path.
        mgr._transition_next_act()
        assert mgr.is_over is True
        assert mgr.player_won is True


# ---------------------------------------------------------------------------
# Test: reward shaping
# ---------------------------------------------------------------------------

class TestRewardShaping:
    def test_shaping_off_by_default(self):
        env = STS2RunEnv(character_id="Ironclad", ascension_level=0)
        assert env.reward_shaping is False

    def test_shaping_on_random_episode_max_acts_one(self):
        """With shaping on, a death after some floor progress yields a
        reward strictly greater than -1.0 (the sparse-only floor)."""
        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            max_acts=1, reward_shaping=True, max_steps=10_000,
        )
        # Try several seeds; at least one should advance >=1 floor.
        any_shaped = False
        for seed in range(10):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed + 31)
            total = 0.0
            done = False
            while not done:
                mask = info["action_mask"]
                action = int(rng.choice(np.where(mask == 1)[0]))
                obs, r, term, trunc, info = env.step(action)
                total += r
                done = term or trunc
            if not env._mgr.player_won and total > -1.0:
                any_shaped = True
                break
        assert any_shaped, "Shaping never produced a bonus above the -1 floor"

    def test_shaping_off_terminal_is_exactly_minus_one(self):
        """Without shaping, a losing run yields exactly -1.0 cumulative reward."""
        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            max_acts=1, reward_shaping=False, max_steps=10_000,
        )
        obs, info = env.reset(seed=0)
        rng = np.random.RandomState(0)
        total = 0.0
        done = False
        while not done:
            mask = info["action_mask"]
            action = int(rng.choice(np.where(mask == 1)[0]))
            obs, r, term, trunc, info = env.step(action)
            total += r
            done = term or trunc
        # Random agent should die (player_won=False); reward must be -1.0.
        if not env._mgr.player_won:
            assert total == pytest.approx(-1.0)


class TestHeuristicShapingOutOfCombat:
    """Regression: pre-boss-rest bonus and curse-pick penalty must fire even
    on non-combat steps (REST_SITE -> map_choice, event curse-pick), where
    ``combat_state`` is None. Earlier versions early-returned 0.0 in that case
    and silently dropped both signals."""

    def test_preboss_rest_fires_outside_combat(self):
        from sts2_env.gym_env.run_env import SHAPING_HEURISTIC_PREBOSS_REST

        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            max_acts=1, reward_shaping=False, heuristic_shaping=True,
        )
        env.reset(seed=0)
        # Force the "was at rest, leaving rest, at floor>=15" precondition.
        env._prev_phase_was_rest = True
        env._prev_floor = 15
        env._prev_curse_count = sum(
            1 for c in env._mgr.run_state.player.deck
            if c.card_type.name == "CURSE"
        )
        # Make sure we're not in combat for this exercise.
        assert env._mgr.get_combat_state() is None or env._mgr.phase != RunManager.PHASE_COMBAT
        bonus = env._compute_heuristic_bonus()
        assert bonus == pytest.approx(SHAPING_HEURISTIC_PREBOSS_REST)

    def test_curse_pick_penalty_fires_outside_combat(self):
        from sts2_env.gym_env.run_env import SHAPING_HEURISTIC_CURSE_PICK_PENALTY
        from sts2_env.cards.factory import create_card
        from sts2_env.core.enums import CardId

        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            max_acts=1, reward_shaping=False, heuristic_shaping=True,
        )
        env.reset(seed=0)
        # Establish baseline curse count from the current deck state.
        env._prev_curse_count = sum(
            1 for c in env._mgr.run_state.player.deck
            if c.card_type.name == "CURSE"
        )
        env._prev_phase_was_rest = False
        # Drop a Curse card directly into the deck to simulate "curse picked
        # during an event/relic step".
        env._mgr.run_state.player.deck.append(create_card(CardId.REGRET))
        bonus = env._compute_heuristic_bonus()
        assert bonus == pytest.approx(-SHAPING_HEURISTIC_CURSE_PICK_PENALTY)


# ---------------------------------------------------------------------------
# Test: boss practice curriculum mode (stage 0)
# ---------------------------------------------------------------------------

class TestBossPracticeMode:
    def test_boss_practice_implies_terminate_after_first_combat(self):
        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            boss_practice_mode=True,
        )
        assert env.boss_practice_mode is True
        assert env.terminate_after_first_combat is True

    def test_reset_lands_in_combat_phase(self):
        """boss_practice_mode skips the map and reset() puts us directly in combat."""
        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            boss_practice_mode=True,
        )
        _, info = env.reset(seed=42)
        assert info["phase"] == RunManager.PHASE_COMBAT
        assert env._mgr.get_combat_state() is not None

    def test_episode_terminates_after_one_combat(self):
        """Episode ends as soon as the single boss combat resolves."""
        env = STS2RunEnv(
            character_id="Ironclad", ascension_level=0,
            boss_practice_mode=True, max_steps=2000,
        )
        for seed in range(5):
            obs, info = env.reset(seed=seed)
            rng = np.random.RandomState(seed + 13)
            done = False
            steps = 0
            while not done:
                mask = info["action_mask"]
                action = int(rng.choice(np.where(mask == 1)[0]))
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
                steps += 1
            assert done, f"seed={seed}: boss-practice episode did not terminate"
            # Combat-only episode is bounded by max_combat_turns, not max_steps.
            assert steps < env.max_steps

    def test_force_pool_rejects_unknown_pool(self):
        from sts2_env.run.run_manager import RunManager
        with pytest.raises(ValueError):
            RunManager(seed=0, force_encounter_pool="not-a-pool")


# ---------------------------------------------------------------------------
# Test: opt-in deck composition feature
# ---------------------------------------------------------------------------

class TestDeckCountsFeature:
    def test_deck_feature_absent_by_default(self):
        from sts2_env.gym_env.run_env import OBS_KEY_DECK_COUNTS
        env = STS2RunEnv(character_id="Ironclad")
        assert env.include_deck_features is False
        assert OBS_KEY_DECK_COUNTS not in env.observation_space.spaces
        obs, _ = env.reset(seed=0)
        assert OBS_KEY_DECK_COUNTS not in obs

    def test_deck_feature_optin_adds_slice(self):
        from sts2_env.gym_env.run_env import (
            OBS_KEY_DECK_COUNTS, NUM_CARD_IDS, DECK_COUNT_NORMALIZER,
        )
        env = STS2RunEnv(character_id="Ironclad", include_deck_features=True)
        assert OBS_KEY_DECK_COUNTS in env.observation_space.spaces
        obs, _ = env.reset(seed=0)
        deck = obs[OBS_KEY_DECK_COUNTS]
        assert deck.shape == (NUM_CARD_IDS,)
        assert deck.dtype == np.float32
        # Ironclad starter deck has 10 cards across 4 unique IDs
        # (Strike x5, Defend x4, Bash x1 in STS1 -- STS2 may vary slightly).
        n_unique = int((deck > 0).sum())
        assert 2 <= n_unique <= 8, f"Unexpected unique card count: {n_unique}"
        # Sum equals deck_size / normalizer
        deck_size = len(env._mgr.run_state.player.deck)
        assert deck.sum() == pytest.approx(deck_size / DECK_COUNT_NORMALIZER, abs=0.01)

    def test_observation_space_contains_obs_with_deck(self):
        env = STS2RunEnv(character_id="Ironclad", include_deck_features=True)
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs)


class TestDeckUpgradedCountsFeature:
    def test_opt_in_only(self):
        from sts2_env.gym_env.run_env import OBS_KEY_DECK_UPGRADED_COUNTS
        env_off = STS2RunEnv(character_id="Ironclad")
        assert OBS_KEY_DECK_UPGRADED_COUNTS not in env_off.observation_space.spaces
        env_on = STS2RunEnv(
            character_id="Ironclad",
            include_deck_features=True,
            include_deck_upgrade_counts=True,
        )
        assert OBS_KEY_DECK_UPGRADED_COUNTS in env_on.observation_space.spaces

    def test_starter_deck_has_no_upgrades(self):
        """Ironclad's starter deck has 0 upgraded cards."""
        from sts2_env.gym_env.run_env import OBS_KEY_DECK_UPGRADED_COUNTS
        env = STS2RunEnv(
            character_id="Ironclad",
            include_deck_features=True,
            include_deck_upgrade_counts=True,
            enable_neow=False,
        )
        obs, _ = env.reset(seed=42)
        assert obs[OBS_KEY_DECK_UPGRADED_COUNTS].sum() == 0.0

    def test_upgraded_cards_show_in_deck_upgraded_counts(self):
        """Inject an upgraded card and verify it appears in the obs slice."""
        from sts2_env.gym_env.run_env import (
            OBS_KEY_DECK_UPGRADED_COUNTS, DECK_COUNT_NORMALIZER,
        )
        from sts2_env.cards.factory import create_card
        from sts2_env.core.enums import CardId

        env = STS2RunEnv(
            character_id="Ironclad",
            include_deck_features=True,
            include_deck_upgrade_counts=True,
            enable_neow=False,
        )
        env.reset(seed=42)
        # Add 2 upgraded Strikes to the deck.
        env._mgr.run_state.player.deck.append(
            create_card(CardId.STRIKE_IRONCLAD, upgraded=True)
        )
        env._mgr.run_state.player.deck.append(
            create_card(CardId.STRIKE_IRONCLAD, upgraded=True)
        )
        obs = env._encode_obs()
        upgraded = obs[OBS_KEY_DECK_UPGRADED_COUNTS]
        assert upgraded.sum() == pytest.approx(2.0 / DECK_COUNT_NORMALIZER, abs=0.01)


class TestEnemyRichFeatures:
    def test_opt_in_only(self):
        from sts2_env.gym_env.run_env import OBS_KEY_ENEMY_RICH_FEATURES
        env_off = STS2RunEnv(character_id="Ironclad")
        assert OBS_KEY_ENEMY_RICH_FEATURES not in env_off.observation_space.spaces
        env_on = STS2RunEnv(
            character_id="Ironclad",
            include_enemy_rich_features=True,
        )
        assert OBS_KEY_ENEMY_RICH_FEATURES in env_on.observation_space.spaces

    def test_shape(self):
        from sts2_env.gym_env.run_env import OBS_KEY_ENEMY_RICH_FEATURES
        from sts2_env.gym_env.observation import (
            ENEMY_RICH_FEATURES, INTENT_BLOCK_SIZE, MAX_INTENTS_PER_MOVE, NUM_EXTRA_ENEMY_POWERS,
        )
        from sts2_env.core.constants import MAX_ENEMIES

        env = STS2RunEnv(
            character_id="Ironclad",
            include_enemy_rich_features=True,
            enable_neow=False,
        )
        sub = env.observation_space.spaces[OBS_KEY_ENEMY_RICH_FEATURES]
        # 3 intents * INTENT_BLOCK_SIZE features + 10 extra powers
        assert sub.shape == (MAX_ENEMIES, MAX_INTENTS_PER_MOVE * INTENT_BLOCK_SIZE + NUM_EXTRA_ENEMY_POWERS)
        assert sub.shape[1] == ENEMY_RICH_FEATURES


class TestPileContentsObs:
    def test_opt_in_only(self):
        from sts2_env.gym_env.run_env import OBS_KEY_PILE_CONTENTS
        env_off = STS2RunEnv(character_id="Ironclad")
        assert OBS_KEY_PILE_CONTENTS not in env_off.observation_space.spaces
        env_on = STS2RunEnv(
            character_id="Ironclad",
            include_pile_contents=True,
        )
        assert OBS_KEY_PILE_CONTENTS in env_on.observation_space.spaces

    def test_initial_combat_has_cards_in_draw(self):
        """At combat start, draw_pile has cards but discard/exhaust are empty."""
        from sts2_env.gym_env.run_env import OBS_KEY_PILE_CONTENTS
        env = STS2RunEnv(
            character_id="Ironclad",
            include_pile_contents=True,
            enable_neow=False,
        )
        obs, info = env.reset(seed=42)
        # Step into combat
        mask = info["action_mask"]
        for _ in range(3):
            valid = np.where(mask == 1)[0]
            obs, _, _, _, info = env.step(int(valid[0]))
            mask = info["action_mask"]
            if info.get("phase") == "COMBAT":
                break
        # Now should be in combat with cards in draw_pile
        if info.get("phase") == "COMBAT":
            pc = obs[OBS_KEY_PILE_CONTENTS]
            assert pc[0].sum() > 0, "draw_pile should have cards at combat start"
            assert pc[2].sum() == 0, "exhaust_pile should be empty at combat start"


class TestMapLookaheadObs:
    def test_opt_in_only(self):
        from sts2_env.gym_env.run_env import OBS_KEY_MAP_LOOKAHEAD
        env_off = STS2RunEnv(character_id="Ironclad")
        assert OBS_KEY_MAP_LOOKAHEAD not in env_off.observation_space.spaces
        env_on = STS2RunEnv(character_id="Ironclad", include_map_lookahead=True)
        assert OBS_KEY_MAP_LOOKAHEAD in env_on.observation_space.spaces

    def test_shape(self):
        from sts2_env.gym_env.run_env import (
            OBS_KEY_MAP_LOOKAHEAD, MAX_MAP_OPTIONS, MAP_LOOKAHEAD_FLOORS,
            NUM_MAP_POINT_TYPES,
        )
        env = STS2RunEnv(character_id="Ironclad", include_map_lookahead=True)
        sub = env.observation_space.spaces[OBS_KEY_MAP_LOOKAHEAD]
        assert sub.shape == (MAX_MAP_OPTIONS, MAP_LOOKAHEAD_FLOORS, NUM_MAP_POINT_TYPES)

    def test_populated_at_map_phase(self):
        """At a real map-choice phase, lookahead should encode at least the
        starting nodes' types (depth 0)."""
        from sts2_env.gym_env.run_env import OBS_KEY_MAP_LOOKAHEAD
        env = STS2RunEnv(
            character_id="Ironclad",
            include_map_lookahead=True,
            enable_neow=False,
        )
        obs, _ = env.reset(seed=42)
        ml = obs[OBS_KEY_MAP_LOOKAHEAD]
        # At least one of the slot's depth-0 rows must be one-hot active.
        depth0_total = ml[:, 0, :].sum()
        assert depth0_total >= 1.0

    def test_zero_outside_map_phase(self):
        """Outside MAP_CHOICE the slice stays zeroed."""
        from sts2_env.gym_env.run_env import OBS_KEY_MAP_LOOKAHEAD
        env = STS2RunEnv(
            character_id="Ironclad",
            include_map_lookahead=True,
            enable_neow=False,
        )
        obs, info = env.reset(seed=42)
        # Step into combat
        for _ in range(5):
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            obs, _, term, trunc, info = env.step(int(valid[0]))
            if info.get("phase") != "MAP_CHOICE" or term or trunc:
                break
        if info.get("phase") != "MAP_CHOICE":
            assert obs[OBS_KEY_MAP_LOOKAHEAD].sum() == 0.0


class TestFutureIntentObs:
    def test_opt_in_only(self):
        from sts2_env.gym_env.run_env import OBS_KEY_FUTURE_INTENTS
        env_off = STS2RunEnv(character_id="Ironclad")
        assert OBS_KEY_FUTURE_INTENTS not in env_off.observation_space.spaces
        env_on = STS2RunEnv(character_id="Ironclad", include_future_intents=True)
        assert OBS_KEY_FUTURE_INTENTS in env_on.observation_space.spaces

    def test_shape(self):
        from sts2_env.gym_env.run_env import OBS_KEY_FUTURE_INTENTS
        from sts2_env.gym_env.observation import (
            FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES,
        )
        from sts2_env.core.constants import MAX_ENEMIES
        env = STS2RunEnv(character_id="Ironclad", include_future_intents=True)
        sub = env.observation_space.spaces[OBS_KEY_FUTURE_INTENTS]
        assert sub.shape == (MAX_ENEMIES, FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES)

    def test_populated_during_combat(self):
        """Walk into the first combat and confirm at least one intent bit is set."""
        from sts2_env.gym_env.run_env import OBS_KEY_FUTURE_INTENTS
        from sts2_env.run.run_manager import RunManager as RM
        env = STS2RunEnv(
            character_id="Ironclad",
            include_future_intents=True,
            enable_neow=False,
        )
        obs, info = env.reset(seed=42)
        for _ in range(20):
            if info.get("phase") == RM.PHASE_COMBAT:
                break
            mask = env.action_masks()
            valid = np.where(mask == 1)[0]
            obs, _, term, trunc, info = env.step(int(valid[0]))
            if term or trunc:
                break
        if info.get("phase") == RM.PHASE_COMBAT:
            assert obs[OBS_KEY_FUTURE_INTENTS].sum() > 0.0

    def test_skips_through_random_branch_state(self):
        """Regression: most Act 1 monsters route via ``RandomBranchState``
        (e.g. Mawler: JAB -> RAND -> {whirlwind, piercing_gaze}). The earlier
        implementation followed ``follow_up_id`` blindly, so when the next
        state was a branch (no intents of its own) the t=0 slot was left
        empty -- the agent never saw the *actual* next-turn intent.

        This test builds a tiny state machine that mirrors that pattern and
        asserts the encoder populates t=0 with the union of branch-reachable
        moves' intents."""
        from sts2_env.gym_env.observation import (
            encode_future_intents, FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES,
            INTENT_TYPES,
        )
        from sts2_env.core.constants import MAX_ENEMIES
        from sts2_env.core.enums import IntentType
        from sts2_env.monsters.state_machine import (
            MonsterAI, MoveState, RandomBranchState,
        )
        from sts2_env.monsters.intents import Intent
        from sts2_env.core.rng import Rng

        def _noop(combat): return None
        states = {
            "JAB": MoveState(
                "JAB", _noop,
                [Intent(IntentType.ATTACK, damage=5, hits=1)],
                follow_up_id="RAND",
            ),
            "WHIRL": MoveState(
                "WHIRL", _noop,
                [Intent(IntentType.ATTACK, damage=8, hits=1)],
                follow_up_id="JAB",
            ),
            "PIERCE": MoveState(
                "PIERCE", _noop,
                [Intent(IntentType.DEBUFF)],
                follow_up_id="JAB",
            ),
        }
        rand = RandomBranchState("RAND")
        rand.add_branch("WHIRL", weight=1.0)
        rand.add_branch("PIERCE", weight=1.0)
        states["RAND"] = rand
        ai = MonsterAI(states, "JAB", rng=Rng(0))

        class _FakeEnemy:
            def __init__(self):
                self.combat_id = "e0"
                self.is_alive = True

        class _FakeCombat:
            def __init__(self, enemy, ai):
                self.enemies = [enemy]
                self.enemy_ais = {"e0": ai}

        combat = _FakeCombat(_FakeEnemy(), ai)
        out = encode_future_intents(combat)
        assert out.shape == (MAX_ENEMIES, FUTURE_INTENT_LOOKAHEAD, NUM_INTENT_TYPES)
        attack_idx = INTENT_TYPES.index(IntentType.ATTACK)
        debuff_idx = INTENT_TYPES.index(IntentType.DEBUFF)
        # t=0: next is RAND -> resolves to {WHIRL(ATTACK), PIERCE(DEBUFF)}.
        # Both bits should be set; nothing else.
        assert out[0, 0, attack_idx] == 1.0
        assert out[0, 0, debuff_idx] == 1.0
        assert out[0, 0, :].sum() == 2.0
        # t=1: walk continues from WHIRL (first reachable), follow_up=JAB ->
        # JAB has ATTACK intent.
        assert out[0, 1, attack_idx] == 1.0
        assert out[0, 1, :].sum() == 1.0


# ---------------------------------------------------------------------------
# Test: Neow event + map look-ahead obs
# ---------------------------------------------------------------------------

class TestNeowEvent:
    def test_default_starts_with_neow(self):
        from sts2_env.run.run_manager import RunManager as RM
        env = STS2RunEnv(character_id="Ironclad")
        assert env.enable_neow is True
        _, info = env.reset(seed=42)
        assert info["phase"] == RM.PHASE_EVENT
        # Neow exposes 3 options (2 positive + 1 cursed).
        assert env._mgr._event_model is not None
        assert env._mgr._event_model.event_id == "Neow"

    def test_disable_neow_starts_at_map(self):
        from sts2_env.run.run_manager import RunManager as RM
        env = STS2RunEnv(character_id="Ironclad", enable_neow=False)
        assert env.enable_neow is False
        _, info = env.reset(seed=42)
        assert info["phase"] == RM.PHASE_MAP_CHOICE

    def test_boss_practice_overrides_neow(self):
        env = STS2RunEnv(
            character_id="Ironclad",
            boss_practice_mode=True,
            enable_neow=True,
        )
        # boss_practice + Neow makes no sense (no map -- so skip Neow too).
        assert env.enable_neow is False


class TestMapOptionsObs:
    def test_map_options_opt_in(self):
        from sts2_env.gym_env.run_env import OBS_KEY_MAP_OPTIONS
        env_off = STS2RunEnv(character_id="Ironclad")
        assert OBS_KEY_MAP_OPTIONS not in env_off.observation_space.spaces
        env_on = STS2RunEnv(character_id="Ironclad", include_map_options=True)
        assert OBS_KEY_MAP_OPTIONS in env_on.observation_space.spaces

    def test_map_options_in_observation_space(self):
        from sts2_env.gym_env.run_env import (
            OBS_KEY_MAP_OPTIONS, MAX_MAP_OPTIONS, NUM_MAP_POINT_TYPES,
        )
        env = STS2RunEnv(character_id="Ironclad", include_map_options=True)
        sub = env.observation_space.spaces[OBS_KEY_MAP_OPTIONS]
        assert sub.shape == (MAX_MAP_OPTIONS, NUM_MAP_POINT_TYPES)

    def test_map_options_populated_at_map_phase(self):
        from sts2_env.gym_env.run_env import OBS_KEY_MAP_OPTIONS
        env = STS2RunEnv(
            character_id="Ironclad",
            enable_neow=False,
            include_map_options=True,
        )
        obs, _ = env.reset(seed=42)
        # At least one of the next-node options must be encoded.
        assert obs[OBS_KEY_MAP_OPTIONS].sum() >= 1.0
        # Each non-zero slot is one-hot.
        for row in obs[OBS_KEY_MAP_OPTIONS]:
            assert row.sum() in (0.0, 1.0)

    def test_map_options_zero_when_not_in_map_phase(self):
        from sts2_env.gym_env.run_env import OBS_KEY_MAP_OPTIONS
        env = STS2RunEnv(
            character_id="Ironclad",
            enable_neow=False,
            include_map_options=True,
        )
        obs, info = env.reset(seed=42)
        # Step into combat to leave MAP_CHOICE.
        mask = info["action_mask"]
        action = int(np.where(mask == 1)[0][0])
        obs, _, _, _, info = env.step(action)
        if info.get("phase") != "MAP_CHOICE":
            assert obs[OBS_KEY_MAP_OPTIONS].sum() == 0.0
# Test: episode-end contract (Gymnasium termination convention)
# ---------------------------------------------------------------------------

class TestEpisodeEndContract:
    """Gymnasium termination convention (see STS2RunEnv docstring): after
    step() reports terminated=True or truncated=True the episode is frozen --
    any further step() raises gymnasium.error.ClosedEnvironmentError and
    reset() clears the guard.  Truncation (step_count reaching max_steps) is
    judged as a loss at the run layer via RunState.lose_run() but is reported
    exclusively through truncated=True (terminated stays False).
    """

    def test_truncation_reports_truncated_and_blocks_further_steps(self):
        env = STS2RunEnv(character_id="Ironclad", max_steps=3)
        env.reset(seed=7)
        terminated = truncated = True
        for _ in range(3):
            obs, reward, terminated, truncated, info = env.step(0)
        assert terminated is False
        assert truncated is True
        # This fork scores a timeout as REWARD_TIMEOUT (-0.5), not the death floor.
        assert reward == REWARD_TIMEOUT
        with pytest.raises(gymnasium.error.ClosedEnvironmentError):
            env.step(0)

    def test_truncation_judged_as_loss_at_run_layer(self):
        """The timeout reward is -1, so truncation ends the run internally
        (RunState.lose_run) to stop the simulation; the Gymnasium
        terminated/truncated separation is preserved in what step() reports.
        """
        env = STS2RunEnv(character_id="Ironclad", max_steps=2)
        env.reset(seed=7)
        env.step(0)
        obs, reward, terminated, truncated, info = env.step(0)
        assert truncated is True
        assert terminated is False
        assert env._mgr.is_over is True
        assert env._mgr.player_won is False

    def test_step_after_termination_raises_closed_env_error(self):
        """A run that ended (win/lose) rejects further steps with
        ClosedEnvironmentError (Gymnasium step-after-done guard)."""
        env = STS2RunEnv(character_id="Ironclad", max_steps=DEFAULT_MAX_STEPS)
        env.reset(seed=7)
        env._mgr.run_state.lose_run()  # force the run to end
        obs, reward, terminated, truncated, info = env.step(0)
        assert terminated is True
        assert truncated is False
        with pytest.raises(gymnasium.error.ClosedEnvironmentError):
            env.step(0)

    def test_action_masks_after_truncation_returns_fallback(self):
        """action_masks() after the episode ended must not crash and must
        still unmask at least one action."""
        env = STS2RunEnv(character_id="Ironclad", max_steps=2)
        env.reset(seed=7)
        env.step(0)
        env.step(0)
        mask = env.action_masks()
        assert mask.shape == (TOTAL_ACTIONS,)
        assert mask.sum() >= 1

    def test_reset_clears_ended_state(self):
        """reset() starts a fresh episode and clears the end-of-episode
        guard, so stepping after reset is legal again."""
        env = STS2RunEnv(character_id="Ironclad", max_steps=2)
        env.reset(seed=7)
        env.step(0)
        env.step(0)  # truncated
        with pytest.raises(gymnasium.error.ClosedEnvironmentError):
            env.step(0)
        env.reset(seed=8)
        obs, reward, terminated, truncated, info = env.step(0)
        assert terminated is False
        assert truncated is False
