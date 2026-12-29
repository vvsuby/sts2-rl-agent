"""Game backend (sts2-cli) tests.

The encoder / action-mapping tests run on trimmed real decision states in
tests/fixtures/game_states.json and need no engine.  The engine tests run
only when STS2_CLI_DIR points at a built sts2-cli (docs/GAME_BACKEND.md).
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sts2_env.core.constants import MAX_ENEMIES, MAX_HAND_SIZE, POTION_ACTION_START, POTION_TARGET_OPTIONS
from sts2_env.core.enums import CardId, IntentType, PowerId
from sts2_env.game import observation as gobs
from sts2_env.game.bot import GameHeuristicBot, choose_action
from sts2_env.game.env import L, _cmd_key, fallback_command, legal_actions
from sts2_env.gym_env import run_env as R
from sts2_env.gym_env.observation import (
    _ENEMY_INTENT_SLOT_OFFSETS as SLOT,
    _ENEMY_POWERS_OFFSET as POWERS,
    INTENT_TYPES,
    card_id_to_int,
)

STATES = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))
ALL_FLAGS = dict(
    include_deck_features=True, include_map_options=True, include_deck_upgrade_counts=True,
    include_enemy_rich_features=True, include_pile_contents=True, include_map_lookahead=True,
    include_future_intents=True,
)
SPACE = R._build_observation_space(**ALL_FLAGS)


def _encode(state, phase="COMBAT"):
    return gobs.encode_state(state, SPACE, phase=phase, total_floor=7, ascension=0)


@pytest.mark.parametrize("name", sorted(STATES))
def test_every_fixture_encodes_inside_the_space(name):
    obs = _encode(STATES[name])
    assert set(obs) == set(SPACE.spaces)
    for key, box in SPACE.spaces.items():
        assert obs[key].dtype == box.dtype and obs[key].shape == box.shape, key
    assert SPACE.contains(obs)


def test_combat_slices_follow_the_json():
    s = STATES["combat_multi"]
    obs = _encode(s)
    assert obs[R.OBS_KEY_HAND_CARD_IDS][0] == card_id_to_int(CardId.BREAKTHROUGH)
    assert obs[R.OBS_KEY_HAND_CARD_IDS][len(s["hand"])] == 0
    assert obs[R.OBS_KEY_COMBAT_SCALAR][0] == pytest.approx(37 / 80)
    assert obs[R.OBS_KEY_COMBAT_SCALAR][2] == pytest.approx(3 / 10)
    assert obs[R.OBS_KEY_HAND_CARD_FEATURES][2, 1] == pytest.approx(6 / 50)  # Strike damage
    assert obs[R.OBS_KEY_HAND_CARD_FEATURES][2, 14] == 1.0  # target any enemy
    assert obs[R.OBS_KEY_PILE_SUMMARY][:3] == pytest.approx([4 / 20, 6 / 20, 0.0])
    fogmog = obs[R.OBS_KEY_ENEMY_FEATURES][1]
    assert fogmog[0] == 1.0 and fogmog[1] == pytest.approx(60 / 74)
    assert fogmog[SLOT[0] + INTENT_TYPES.index(IntentType.ATTACK)] == 1.0
    assert fogmog[SLOT[0] + len(INTENT_TYPES)] == pytest.approx(8 / 30)
    assert fogmog[SLOT[1] + INTENT_TYPES.index(IntentType.BUFF)] == 1.0  # second intent
    assert fogmog[POWERS] == pytest.approx(1 / 10)  # Vulnerable 1
    assert not obs[R.OBS_KEY_ENEMY_FEATURES][2:].any()
    assert obs[R.OBS_KEY_RELICS].sum() == 3
    potions = obs[R.OBS_KEY_POTIONS].reshape(-1, R.NUM_POTIONS)
    assert potions[:2].sum() == 2 and potions[2:].sum() == 0
    assert obs[R.OBS_KEY_RUN_SCALAR][9 + R._PHASE_INDEX["COMBAT"]] == 1.0


def test_multi_hit_attack_is_encoded_as_multi_attack():
    row = _encode(STATES["combat_multi_hit"])[R.OBS_KEY_ENEMY_FEATURES][0]
    assert row[SLOT[0] + INTENT_TYPES.index(IntentType.MULTI_ATTACK)] == 1.0
    assert row[SLOT[0] + len(INTENT_TYPES)] == pytest.approx(4 / 30)  # per-hit damage
    assert row[SLOT[0] + len(INTENT_TYPES) + 1] == pytest.approx(2 / 5)


def test_player_powers_reach_the_combat_scalar():
    s = copy.deepcopy(STATES["combat_player_powers"])
    s["player_powers"] = [{"name": "Strength", "amount": 4}, {"name": "Weak", "amount": 2}]
    cs = _encode(s)[R.OBS_KEY_COMBAT_SCALAR]
    assert cs[4] == pytest.approx(4 / 20) and cs[7] == pytest.approx(2 / 20)


def test_non_combat_states_leave_combat_slices_empty():
    obs = _encode(STATES["map_select"], phase="MAP_CHOICE")
    assert not obs[R.OBS_KEY_HAND_CARD_IDS].any() and not obs[R.OBS_KEY_ENEMY_FEATURES].any()
    assert obs[R.OBS_KEY_MAP_OPTIONS][:3, R._MAP_POINT_TYPE_INDEX["MONSTER"]].tolist() == [1, 1, 1]
    assert obs[R.OBS_KEY_DECK_COUNTS][CardId.STRIKE_IRONCLAD.value - 1] > 0


def test_name_mapping_and_unmapped_counting():
    assert gobs.card_id("CARD.BLUR") == CardId.BLUR_CARD
    assert gobs.card_id("CARD.SLOTH") == CardId.SLOTH_STATUS
    assert gobs.relic_name("Burning Blood") == "BURNING_BLOOD"
    assert gobs.power_id("Vulnerable") == PowerId.VULNERABLE
    assert gobs.power_id("FLEX_POTION_POWER.title") == PowerId.FLEX_POTION
    assert gobs.potion_id("Colorless Potion") is not None
    before = gobs.UNMAPPED[("card", "CARD.NOT_A_CARD")]
    assert gobs.card_id("CARD.NOT_A_CARD") is None
    assert gobs.UNMAPPED[("card", "CARD.NOT_A_CARD")] == before + 1


def test_combat_actions_use_the_simulator_layout():
    s = STATES["combat_multi"]
    legal = legal_actions(s)
    assert legal[0] == {"cmd": "action", "action": "end_turn"}
    assert legal[1]["args"] == {"card_index": 0}  # AllEnemies: untargeted slot
    strike = 1 + MAX_HAND_SIZE + 2 * MAX_ENEMIES
    assert legal[strike]["args"] == {"card_index": 2, "target_index": 0}
    assert legal[strike + 1]["args"] == {"card_index": 2, "target_index": 1}
    assert strike + 2 not in legal  # only two enemies alive
    assert legal[POTION_ACTION_START + 1 * POTION_TARGET_OPTIONS]["args"] == {"potion_index": 1}
    assert fallback_command(s)["action"] == "end_turn"


def test_non_combat_actions():
    m = legal_actions(STATES["map_select"])
    assert sorted(m) == [L.map_start, L.map_start + 1, L.map_start + 2]
    assert m[L.map_start + 2]["args"] == {"col": 5, "row": 1}
    cr = legal_actions(STATES["card_reward"])
    assert cr[L.card_reward_start + 3]["action"] == "skip_card_reward"
    assert cr[L.card_reward_start + 2]["args"] == {"card_index": 2}
    rest = legal_actions(STATES["rest_site"])
    assert sorted(rest) == [L.rest_start, L.rest_start + 1]
    assert sorted(legal_actions(STATES["event_choice"])) == [L.event_start + k for k in range(3)]
    shop = legal_actions(STATES["shop"])
    assert shop[L.shop_start]["action"] == "leave_room"
    # 7 cards + 3 potions + removal are affordable: 9 buy slots, the other 2 past the flat layout.
    from sts2_env.game.env import OVERFLOW
    assert sorted(shop) == [L.shop_start + k for k in range(L.shop_size)] + [OVERFLOW + 9, OVERFLOW + 10]
    assert shop[L.shop_start + 1]["action"] == "remove_card"
    assert not any(v["action"] == "buy_relic" for v in shop.values())  # relics cost > gold
    assert fallback_command(STATES["shop"])["action"] == "leave_room"
    assert legal_actions(STATES["game_over"]) == {}


def test_pointless_moves_are_masked():
    rest = copy.deepcopy(STATES["rest_site"])
    rest["player"]["hp"] = rest["player"]["max_hp"]
    assert [v["args"]["option_index"] for v in legal_actions(rest).values()] == [1]  # no HEAL at full HP
    rest["player"]["relics"].append({"name": "Dream Catcher"})  # resting still gives a card reward
    assert len(legal_actions(rest)) == 2
    fight = copy.deepcopy(STATES["combat_multi"])
    fight["player"]["potions"] = [{"index": 0, "name": "Blood Potion", "target_type": "AnyPlayer"}]
    blood = POTION_ACTION_START
    assert blood in legal_actions(fight)
    fight["player"]["hp"] = fight["player"]["max_hp"]
    assert blood not in legal_actions(fight)


def test_no_op_event_options_can_be_skipped():
    event = {"decision": "event_choice", "options": [{"index": 0}, {"index": 1}]}
    nab = legal_actions(event)[L.event_start]
    assert set(legal_actions(event)) == {L.event_start, L.event_start + 1}
    assert set(legal_actions(event, skip={_cmd_key(nab)})) == {L.event_start + 1}


def test_bundle_select_uses_the_card_reward_slots():
    legal = legal_actions({"decision": "bundle_select", "bundles": [{"index": 0}, {"index": 1}]})
    assert legal == {
        L.card_reward_start: {"cmd": "action", "action": "select_bundle", "args": {"bundle_index": 0}},
        L.card_reward_start + 1: {"cmd": "action", "action": "select_bundle", "args": {"bundle_index": 1}},
    }


def test_card_select_single_and_multi():
    single = STATES["card_select"]
    legal = legal_actions(single)
    assert legal[1]["args"] == {"indices": "0"} and 0 not in legal  # min_select 1: no skip
    multi = dict(single, min_select=2, max_select=2)
    legal = legal_actions(multi)
    assert legal[1] == {"toggle": 0} and 0 not in legal
    legal = legal_actions(multi, selected={0, 3})
    assert legal[0]["args"] == {"indices": "0,3"}
    assert 1 + 1 not in legal and 1 + 3 not in legal  # full: add-only, only confirm is left
    legal = legal_actions(multi, selected={0})
    assert 1 + 0 not in legal and legal[1 + 1] == {"toggle": 1}  # a picked card stays picked
    assert fallback_command(multi)["args"] == {"indices": "0,1"}


def test_a_fight_without_progress_is_noticed():
    from sts2_env.game.env import STS2GameEnv
    env = object.__new__(STS2GameEnv)
    env.stall_turns, env._stall, env._in_combat = 3, (None, 0, 0, 0), True

    def turn(n, *hp, name="Leaf Slime", top=20):
        env._state = {"decision": "combat_play", "round": n, "enemies": [{"id": name, "hp": h, "max_hp": top} for h in hp]}
        return env._no_progress()
    assert [turn(n, 14) for n in (1, 1, 2, 3, 4, 4, 5)] == [False] * 6 + [True]  # three whole turns at 14 HP after the first
    assert not turn(5, 13) and [turn(n, 14) for n in (6, 7, 8, 9)] == [False] * 3 + [True]  # healed: 13 stays the mark
    assert not turn(9, 14, 9) and not turn(10, 14, 9)  # a summon
    assert not turn(11, 14) and not turn(12, 40, top=40)  # a death, another phase
    assert not turn(1, 40, top=40) and env._stall[3] == 0  # the next fight


def test_a_list_the_engine_sends_as_0_is_the_one_before():
    """STS2_DELTA. Until 12-23 draw_order stayed 0: the privileged critic saw the draw order in a third of its states."""
    import io
    import types

    from sts2_env.game.client import GameClient
    piles, own = ("draw_pile", "discard_pile", "exhaust_pile", "draw_order"), ("deck", "relics")
    full = {**{k: [k] for k in piles}, "player": {k: [k] for k in own}}
    same = {**dict.fromkeys(piles, 0), "player": dict.fromkeys(own, 0)}
    client = GameClient.__new__(GameClient)
    client.timeout, client._kept, client._finalizer = 5.0, {}, None
    client._proc = types.SimpleNamespace(stdout=io.BytesIO(b"".join(json.dumps(x).encode() + b"\n" for x in (full, same))))
    assert client._read() == client._read() == full
    client._proc = None


def test_missing_cli_dir_is_a_clear_error(monkeypatch):
    from sts2_env.game.env import STS2GameEnv

    monkeypatch.delenv("STS2_CLI_DIR", raising=False)
    with pytest.raises(RuntimeError, match="STS2_CLI_DIR"):
        STS2GameEnv()


# ------------------------------------------------------------------------ bot

def _mask(state, selected=frozenset()):
    mask = np.zeros(R.TOTAL_ACTIONS, dtype=np.int8)
    for k in legal_actions(state, selected):
        if k < len(mask):  # as STS2GameEnv.action_masks: overflow offers are for the token policy only
            mask[k] = 1
    if not mask.any():
        mask[0] = 1
    return mask


def _variants(state):
    """The fixture plus low / full HP, broke / rich and a late round."""
    yield state
    for hp, gold, rnd in ((1, 0, 9), (80, 999, 1)):
        s = copy.deepcopy(state)
        s.setdefault("player", {}).update(hp=hp, gold=gold)
        s["round"] = rnd
        yield s


@pytest.mark.parametrize("name", sorted(STATES))
def test_bot_always_picks_a_masked_action(name):
    for s in _variants(STATES[name]):
        mask = _mask(s)
        assert mask[choose_action(s, mask)]


def test_bot_combat_rules():
    s = STATES["combat_multi"]
    pick = legal_actions(s)[choose_action(s, _mask(s))]
    # Strike kills the 6-HP Eye with Teeth: kill bonus beats every other play.
    assert pick["action"] == "play_card" and pick["args"] == {"card_index": 2, "target_index": 0}
    idle = dict(s, hand=[dict(c, can_play=False) for c in s["hand"]], player=dict(s["player"], potions=[]))
    assert choose_action(idle, _mask(idle)) == L.combat_start  # nothing to play: end turn


def test_bot_out_of_combat_rules():
    rest = copy.deepcopy(STATES["rest_site"])
    assert choose_action(rest, _mask(rest)) == L.rest_start + 1  # 62/80 HP: smith
    rest["player"]["hp"] = 20
    assert choose_action(rest, _mask(rest)) == L.rest_start  # 20/80 HP: heal
    reward = STATES["card_reward"]
    assert choose_action(reward, _mask(reward)) == L.card_reward_start + 2  # Anger is a strong pick
    shop = STATES["shop"]
    # removal (18 with a deck over 12) beats any card; it used to be cut off past the 9 buy slots
    assert legal_actions(shop)[choose_action(shop, _mask(shop))]["action"] == "remove_card"


def test_bot_card_select_toggles_then_confirms():
    s = dict(STATES["card_select"], min_select=2, max_select=3)
    s["context"] = dict(s["context"], room_type="Shop")
    s["cards"] = s["cards"] + [{"index": 5, "id": "CARD.REGRET", "type": "Curse", "cost": -1}]
    selected: set[int] = set()
    for _ in range(10):
        mask = _mask(s, selected)
        a = choose_action(s, mask, selected)
        assert mask[a]
        if a == L.combat_start:
            break
        assert a - 1 not in selected  # never un-toggles
        selected.add(a - 1)
    assert a == L.combat_start and len(selected) == 2 and 5 in selected  # the curse goes first


# --------------------------------------------------------------------- engine

needs_engine = pytest.mark.skipif(not os.environ.get("STS2_CLI_DIR"), reason="STS2_CLI_DIR not set")
CHARACTERS = ["Ironclad", "Silent", "Defect", "Regent", "Necrobinder"]


def _play(env, seed, action_seed):
    rng = np.random.default_rng(action_seed)
    obs, info = env.reset(seed=seed)
    trace, done, terminated = [], False, False
    while not done:
        assert env.observation_space.contains(obs)
        mask = env.action_masks()
        assert mask.any() and (mask == info["action_mask"]).all()
        obs, reward, terminated, truncated, info = env.step(int(rng.choice(np.flatnonzero(mask))))
        trace.append((info["decision"], info["floor"], info["hp"], info["gold"], round(reward, 6)))
        done = terminated or truncated
    assert env.observation_space.contains(obs)
    return trace, terminated, info


@needs_engine
def test_game_env_spaces_match_the_simulator():
    from sts2_env.game.env import STS2GameEnv

    env = STS2GameEnv(**ALL_FLAGS)
    assert env.observation_space == SPACE
    assert env.action_space.n == R.TOTAL_ACTIONS


@needs_engine
@pytest.mark.parametrize("character", CHARACTERS)
def test_random_runs_finish_without_engine_errors(character):
    from sts2_env.game.env import STS2GameEnv

    env = STS2GameEnv(character_id=character, reward_shaping=True, heuristic_shaping=True, **ALL_FLAGS)
    try:
        for seed in (0, 1):
            trace, terminated, info = _play(env, seed, action_seed=seed)
            assert terminated, info  # reached game over, not truncated
            assert info["engine_error"] is None and info["decision"] == "game_over"
            assert len(trace) > 10
    finally:
        env.close()


@needs_engine
def test_card_rewards_asked_on_the_command_thread_reach_the_client():
    """Orrery offers five card rewards when obtained. A relic obtained while the engine handles a command
    (a shop entered with Lord's Parasol, a relic reward collected) asks for them on the thread that reads
    commands; until 2026-12-18 the engine then waited five minutes for a command it could not read."""
    from sts2_env.game.client import GameClient

    client = GameClient(timeout=20.0)
    try:
        client.start()
        state = client.request({"cmd": "start_run", "character": "Ironclad", "seed": "11", "ascension": 10})
        deck = len(state["player"]["deck"])
        state = client.request({"cmd": "obtain_relic", "relic": "ORRERY"})
        choices = 0
        while state.get("decision") == "card_reward":
            choices += 1
            pick = {"action": "select_card_reward", "args": {"card_index": 0}} if choices % 2 else {"action": "skip_card_reward"}
            state = client.request({"cmd": "action", **pick})
        assert choices == 5 and state["decision"] == "event_choice"  # back at the opening event
        assert len(state["player"]["deck"]) == deck + 3  # three picked, two skipped
        assert any(r["id"] == "RELIC.ORRERY" for r in state["player"]["relics"])
    finally:
        client.close()


@needs_engine
def test_same_seed_same_run():
    from sts2_env.game.env import STS2GameEnv

    env = STS2GameEnv(reward_shaping=True)
    try:
        first, _, _ = _play(env, seed=7, action_seed=3)
        second, _, _ = _play(env, seed=7, action_seed=3)
    finally:
        env.close()
    assert first == second


@needs_engine
def test_prefetched_reset_plays_the_same_runs():
    from sts2_env.game.env import STS2GameEnv

    def two_runs(prefetch):
        env = STS2GameEnv(reward_shaping=True, prefetch_reset=prefetch)
        try:
            first, _, _ = _play(env, seed=11, action_seed=0)
            spare = env._spare[1] if prefetch else None
            second, _, _ = _play(env, seed=None, action_seed=1)
            assert not prefetch or env._client is spare  # the second run used the prefetched engine
            return first, second
        finally:
            env.close()

    assert two_runs(True) == two_runs(False)


@needs_engine
@pytest.mark.parametrize("character", CHARACTERS)
def test_bot_finishes_a_run(character):
    from sts2_env.game.env import STS2GameEnv

    env = STS2GameEnv(character_id=character, reward_shaping=True, **ALL_FLAGS)
    bot = GameHeuristicBot()
    try:
        obs, info = env.reset(seed=0)
        done, steps = False, 0
        while not done:
            action = bot.select(env)
            assert env.action_masks()[action]
            obs, reward, terminated, truncated, info = env.step(action)
            done, steps = terminated or truncated, steps + 1
    finally:
        env.close()
    assert terminated and info["engine_error"] is None, info
    assert steps > 10


@needs_engine
def test_next_moves_predict_the_next_roll(monkeypatch):
    """Moves the game rolls are told as "random" (the roll itself stays hidden): only the others are a promise (163 of 163 on v0.115.0)."""
    from sts2_env.game.env import STS2GameEnv

    for k in ("STS2_TOKENS", "STS2_LEAN"):  # env.sh sets them; they leave the moves out of the state
        monkeypatch.delenv(k, raising=False)
    env = STS2GameEnv(reward_shaping=True)
    bot = GameHeuristicBot()
    hits = total = 0
    try:
        for seed in range(2):
            env.reset(seed=seed)
            last, done = None, False
            while not done:
                s = env._state
                if s.get("decision") == "combat_play":
                    if last and s["round"] == last["round"] + 1:  # last = final state before the roll
                        now = {(e["index"], e["name"]): e.get("move_id") for e in s["enemies"]}
                        for e in last["enemies"]:
                            plan = (e.get("next_moves") or [{}])[0]
                            if plan.get("step") == 1 and not plan.get("random") and not plan.get("cond") and (e["index"], e["name"]) in now:
                                total += 1
                                hits += plan["id"] == now[(e["index"], e["name"])]
                    last = s
                _, _, terminated, truncated, _ = env.step(bot.select(env))
                done = terminated or truncated
    finally:
        env.close()
    assert total > 20 and hits / total > 0.9, (hits, total)


def _run_script(name, *args, timeout=600):
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONUTF8="1")
    return subprocess.run(
        [sys.executable, str(repo / "scripts" / name), *args],
        cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )


@needs_engine
def test_collect_bc_dataset_on_the_game_backend(tmp_path):
    out = tmp_path / "bc.npz"
    r = _run_script("collect_bc_dataset.py", "--backend", "game", "--episodes", "2", "--workers", "2",
                    "--max-acts", "1", "--end-on-act-clear", "--out", str(out))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    with np.load(out) as data:
        n = data["action"].shape[0]
        assert n > 0 and data["episode_length"].sum() == n
        assert data["action_mask"][np.arange(n), data["action"]].all()
        assert {k[len("obs__"):] for k in data.files if k.startswith("obs__")} == set(SPACE.spaces)


@needs_engine
def test_parallel_ppo_on_the_game_backend(tmp_path):
    r = _run_script("train_full_run.py", "--backend", "game", "--n-envs", "2", "--n-eval-envs", "1",
                    "--total-timesteps", "64", "--n-steps", "32", "--batch-size", "32", "--n-epochs", "1",
                    "--max-acts", "1", "--baseline-episodes", "0", "--final-eval-episodes", "0",
                    "--output-dir", str(tmp_path))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "final_model.zip").is_file()
