"""Token policy: entity view and model (no engine needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sts2_env.game.entities import K, T, encode_entities
from sts2_env.game.entity_model import SIZES, EntityPolicy, collate
from sts2_env.game.env import legal_actions

STATES = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(STATES))
def test_candidates_are_the_legal_actions(name):
    s = STATES[name]
    legal = legal_actions(s)
    e = encode_entities(s, legal)
    assert sorted(e["cand_action"].tolist()) == sorted(legal)
    assert len(e["tok_type"]) == len(e["tok_num"]) >= 1
    assert (e["cand_src"] < len(e["tok_type"])).all() and (e["cand_tgt"] < len(e["tok_type"])).all()
    # every card play and potion points at its card / potion token
    for kind, src in zip(e["cand_kind"], e["cand_src"]):
        if kind in (K["play_card"], K["use_potion"], K["select_map_node"]):
            assert src >= 0


def test_enemy_moves_become_tokens_on_the_enemy_slot():
    s = json.loads(json.dumps(next(v for v in STATES.values() if v.get("enemies"))))
    e = s["enemies"][0]
    e["move_id"] = "BITE_MOVE"
    e["next_moves"] = [{"step": 1, "id": "GROWL_MOVE", "random": True, "cond": False, "intents": [{"type": "Buff"}]},
                       {"step": 2, "id": "BITE_MOVE", "random": False, "cond": False,
                        "intents": [{"type": "Attack", "damage": 7, "hits": 2, "total_damage": 14}]}]
    x = encode_entities(s, legal_actions(s))
    moves = [i for i, t in enumerate(x["tok_type"]) if t == T["move"]]
    assert len(moves) == 3 and {int(x["tok_slot"][i]) for i in moves} == {1}


def test_a_roll_shows_every_move_it_can_land_on_with_its_chance():
    """The forecast never holds the roll: one token per possible move, 1 - chance in MOVE_DOUBT; a sure
    move (and a plan without chances, from an older engine) reads 0 there, as before the column was used."""
    from sts2_env.game.entities import MOVE_DOUBT
    s = json.loads(json.dumps(next(v for v in STATES.values() if v.get("enemies"))))
    e = s["enemies"][0]
    e["move_id"] = "BITE_MOVE"
    e["next_moves"] = [{"step": 1, "id": "CHARGE_MOVE", "random": False, "cond": False, "prob": 1.0, "intents": [{"type": "Buff"}]},
                       {"step": 2, "id": "GROWL_MOVE", "random": True, "cond": False, "prob": 0.75, "intents": [{"type": "Buff"}]},
                       {"step": 2, "id": "BITE_MOVE", "random": True, "cond": False, "prob": 0.25,
                        "intents": [{"type": "Attack", "damage": 7}]}]
    x = encode_entities(s, legal_actions(s))
    moves = [i for i, t in enumerate(x["tok_type"]) if t == T["move"]]
    assert x["tok_num3"][moves, MOVE_DOUBT].tolist() == [0.0, 0.0, 0.25, 0.75]
    for mv in e["next_moves"]:
        del mv["prob"]
    y = encode_entities(s, legal_actions(s))
    assert not y["tok_num3"][moves].any()


def test_model_scores_only_real_candidates():
    xs = [encode_entities(s, legal_actions(s)) for s in STATES.values() if legal_actions(s)]
    b = collate(xs)
    for size in SIZES:
        logits, value = EntityPolicy(**SIZES[size])(b)
        assert torch.isfinite(logits[b["cand_mask"]]).all() and (logits[~b["cand_mask"]] < -1e8).all()
        assert value.shape == (len(xs),)


@pytest.mark.parametrize("dev, half", [("cpu", False), ("cuda", False), ("cuda", True)])
def test_the_acting_model_answers_like_the_model_and_follows_its_weights(dev, half):
    """GraphedPolicy on a few rows (on a GPU: recorded graphs), before and after the learner's new weights came in.
    With the encoder in bf16 the graphs must read the weights at each replay (the --amp bug of 12-11 to 12-22)."""
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    from sts2_env.game.entity_model import GraphedPolicy
    torch.manual_seed(0)
    xs = [encode_entities(s, legal_actions(s)) for s in STATES.values() if legal_actions(s)][:6]
    b, model = collate(xs, dev), EntityPolicy(**SIZES["student"]).to(dev).eval()
    for q in (model.num3.weight, model.stat_emb.weight, model.cand_num.weight):  # they start at zero: nothing would show
        torch.nn.init.normal_(q, std=0.1)
    model.half, act = half, GraphedPolicy(model, 8)
    old = None
    for step in range(2):
        with torch.inference_mode():
            want, value = model(b)
        got, v = act(xs)
        assert act.broken == (dev == "cpu") and torch.allclose(got[b["cand_mask"]], want[b["cand_mask"]], atol=0.05 if half else 1e-4)
        assert torch.allclose(v, value, atol=0.05 if half else 1e-4)
        assert old is None or (got - old)[b["cand_mask"]].abs().max() > 0.1
        old = got.clone()
        with torch.no_grad():
            for q in model.parameters():
                q.mul_(1.2)


def test_about_to_blow_enemy_reads_as_no_hp():
    # A beaten WaterfallGiant sits at 999,999,999 HP for a turn: as raw input it was a 1e7 feature,
    # and the damage shaping paid ~2e6 when it exploded.
    s = json.loads(json.dumps(next(v for v in STATES.values() if v.get("enemies"))))
    for hp in (999_999_999, 999_999_965):  # hits lower hp; max_hp stays on the sentinel
        s["enemies"][0].update(hp=hp, max_hp=999_999_999)
        x = encode_entities(s, legal_actions(s))
        assert abs(x["tok_num"]).max() < 100
    from sts2_env.game.env import STS2GameEnv
    env = object.__new__(STS2GameEnv)
    env._state, env._in_combat = s, True
    assert env._enemy_hp() == sum(e.get("hp") or 0 for e in s["enemies"][1:])


def test_enemy_damage_shaping_ignores_revives_escapes_and_fight_entry():
    from sts2_env.game.env import STS2GameEnv
    env = object.__new__(STS2GameEnv)
    env._prev_enemy_hp, env._prev_enemies, env._prev_in_combat = 0, [], False

    def step(decision, enemies=None, in_combat=True):
        env._state, env._in_combat = {"decision": decision, "enemies": enemies}, in_combat
        return env._enemy_hp_drop()

    seg = lambda hp: {"name": "Decimillipede", "hp": hp, "max_hp": 50}
    hop = lambda hp, esc: {"name": "Thieving Hopper", "hp": hp, "max_hp": 84,
                           "intents": [{"type": "Escape"}] if esc else [{"type": "Attack"}]}
    assert step("combat_play", [seg(50), seg(50)]) == 0          # entering a fight pays nothing
    assert step("combat_play", [seg(50)]) == 50                  # a segment dies
    assert step("combat_play", [seg(50), seg(25)]) == -25        # it reattaches: paid back
    assert step("combat_play", [seg(50), seg(25), hop(84, False)]) == -84  # a summon
    assert step("combat_play", [seg(50), seg(25), hop(40, True)]) == 44
    assert step("card_reward", None, in_combat=False) == 75      # the rest die; the hopper ran off with 40
    assert step("combat_play", [seg(30)]) == 0                   # next fight
    assert step("game_over", None, in_combat=False) == 0         # a lost run pays nothing


def test_fallen_enemies_are_seen_but_not_targeted():
    s = json.loads(json.dumps(next(v for v in STATES.values() if v.get("enemies"))))
    before = encode_entities(s, legal_actions(s))
    s["fallen"] = [{"name": "Decimillipede", "max_hp": 50, "move_id": "REATTACH_MOVE", "powers": [{"name": "Reattach", "amount": 25}]}]
    after = encode_entities(s, legal_actions(s))
    assert len(after["tok_type"]) == len(before["tok_type"]) + 3
    assert (after["cand_tgt"] == before["cand_tgt"]).all() and (after["cand_action"] == before["cand_action"]).all()
    from sts2_env.game.entities import _OFF
    enemies = [r for t, r in zip(after["tok_type"], after["tok_num"]) if t == T["enemy"]]
    assert sum(r[_OFF["enemy"] + 9] == 1.0 for r in enemies) == 1


def test_crystal_sphere_offers_every_hidden_cell_with_both_tools():
    s = json.loads(json.dumps(next(iter(STATES.values()))))
    grid = ["#" * 11 for _ in range(11)]
    grid[5] = "#####G.####"   # an uncovered piece of gold at (5,5), (6,5) uncovered and empty
    s.update(decision="crystal_sphere", grid=grid, divinations_left=3)
    legal = legal_actions(s)
    assert len(legal) == (121 - 2) * 2
    e = encode_entities(s, legal)
    assert (e["cand_src"] >= 0).all()
    from sts2_env.game.entities import _OFF
    row = lambda x, y, tool: e["tok_num"][e["cand_src"][[legal[a]["args"] == {"x": x, "y": y, "tool": tool}
                                                         for a in e["cand_action"]].index(True)]]
    near, far = row(4, 5, "big"), row(0, 0, "small")
    o = _OFF["option"]
    assert near[o:o + 4].tolist() == pytest.approx([0.0, 8 / 9, 1 / 9, 0.0])   # covers the uncovered gold at (5,5)
    assert far[o:o + 4].tolist() == pytest.approx([1.0, 1 / 9, 0.0, 0.0])


def test_full_belt_and_the_other_buttons_of_a_card_reward():
    """A potion reward with a full belt: leave it, or take it for a potion held. Driftwood and Pael's Wing: one more button."""
    s = json.loads(json.dumps(next(v for v in STATES.values() if v.get("decision") == "card_reward")))
    plain, n = encode_entities(s, legal_actions(s)), len(legal_actions(s))
    legal = legal_actions(s | {"other_options": ["REROLL", "SACRIFICE"]})
    e = encode_entities(s | {"other_options": ["REROLL", "SACRIFICE"]}, legal)
    assert len(legal) == n + 2 and len(e["tok_type"]) == len(plain["tok_type"]) + 2
    more = [i for i, k in enumerate(e["cand_action"]) if legal[k]["action"] == "card_reward_option"]
    assert (e["cand_kind"][more] == K["choose_option"]).all() and len(set(e["cand_src"][more])) == 2 and (e["cand_src"][more] >= 0).all()

    potion = lambda i, x: {"index": i, "id": f"POTION.{x}", "name": x, "target_type": "Self", "vars": {"Block": 12}}
    s["player"]["potions"] = [potion(0, "FIRE_POTION"), potion(1, "BLOCK_POTION")]
    s = {"decision": "potion_reward", "context": s.get("context"), "player": s["player"], "potion": potion(0, "BLOOD_POTION")}
    legal = legal_actions(s)
    assert sorted((v["action"], (v.get("args") or {}).get("potion_index")) for v in legal.values()) == [("skip_potion", None), ("take_potion", 0), ("take_potion", 1)]
    e = encode_entities(s, legal)
    take = [i for i, k in enumerate(e["cand_action"]) if legal[k]["action"] == "take_potion"]
    assert len(set(e["cand_src"][take])) == 1 and len(set(e["cand_tgt"][take])) == 2  # one potion on offer, two that can go
    assert (e["tok_type"][e["cand_src"][take]] == T["potion"]).all() and (e["tok_type"][e["cand_tgt"][take]] == T["potion"]).all()
    assert (e["cand_kind"][take] == K["buy_potion"]).all()


def test_candidate_values_from_engine_numbers():
    from sts2_env.game.entities import encode_entities
    strike = {"index": 0, "id": "CARD.STRIKE_IRONCLAD", "cost": 1, "can_play": True, "target_type": "AnyEnemy",
              "stats": {"damage": 6}, "damage_by_target": [{"target_index": 0, "damage": 6}, {"target_index": 1, "damage": 6}]}
    defend = {"index": 1, "id": "CARD.DEFEND_IRONCLAD", "cost": 1, "can_play": True, "target_type": "Self", "stats": {"block": 5}}
    state = {"decision": "combat_play", "energy": 2, "player": {"hp": 44, "max_hp": 80, "block": 5},
             "hand": [strike, defend],
             "enemies": [{"index": 0, "name": "Toadpole", "hp": 17, "max_hp": 21, "block": 0, "intents": [{"type": "Attack", "damage": 8}]},
                         {"index": 1, "name": "Toadpole", "hp": 4, "max_hp": 21, "block": 2,
                          "intents": [{"type": "Attack", "damage": 4, "hits": 3, "total_damage": 12}]}]}
    legal = {0: {"action": "end_turn"}, 1: {"action": "play_card", "args": {"card_index": 0, "target_index": 0}},
             2: {"action": "play_card", "args": {"card_index": 0, "target_index": 1}},
             3: {"action": "play_card", "args": {"card_index": 1}}}
    f = encode_entities(state, legal)["cand_num"]
    # incoming 8 + 12 = 20 against 5 block: 15 gets through
    assert f[0] == pytest.approx([0, 0, 0, 0, 0, 15 / 30, 0, 2 / 5, 15 / 30, 0])
    assert f[1] == pytest.approx([6 / 30, 0, 6 / 17, 0, 0, 0, 0, 1 / 5, 15 / 30, 0])
    assert f[2] == pytest.approx([4 / 30, 1, 1, 0, 0, 0, 0, 1 / 5, 3 / 30, 0])  # 6 - 2 block = 4 = its HP: a kill; 8 - 5 then
    assert f[3] == pytest.approx([0, 0, 0, 5 / 30, 0, 0, 0, 1 / 5, 10 / 30, 0])


def test_old_checkpoint_scores_unchanged_with_candidate_values():
    import torch
    from sts2_env.game.entity_model import EntityPolicy, collate
    m = EntityPolicy()
    old = {k: v for k, v in m.state_dict().items() if not k.startswith("cand_num.")}
    m2 = EntityPolicy()
    missing, _ = m2.load_state_dict(old, strict=False)
    assert all(k.startswith("cand_num.") for k in missing)
    import numpy as np
    from sts2_env.game.entities import NUM_DIM, CAND_DIM
    s = {"tok_type": np.ones(5, np.int64), "tok_id": np.arange(1, 6), "tok_slot": np.zeros(5, np.int64),
         "tok_num": np.ones((5, NUM_DIM), np.float32), "cand_kind": np.zeros(3, np.int64),
         "cand_src": np.arange(3), "cand_tgt": -np.ones(3, np.int64), "cand_num": np.ones((3, CAND_DIM), np.float32)}
    b = collate([s])
    with torch.no_grad():
        no_vals = collate([{k: v for k, v in s.items() if k != "cand_num"}])
        assert torch.equal(m2(b)[0], m2(no_vals)[0])


def test_reward_overrides_are_per_env(tmp_path):
    import pytest
    from sts2_env.game.env import STS2GameEnv
    from sts2_env.gym_env import run_env as R
    dll = tmp_path / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()  # no engine is started: only the constructor runs
    env = STS2GameEnv(cli_dir=tmp_path, rewards={"REWARD_WIN": 4.0, "SHAPING_ENEMY_DAMAGE_WEIGHT": 0.0})
    assert env.R.REWARD_WIN == 4.0 and env.R.SHAPING_ENEMY_DAMAGE_WEIGHT == 0.0
    assert R.REWARD_WIN == 1.0 and STS2GameEnv(cli_dir=tmp_path).R.REWARD_WIN == 1.0
    with pytest.raises(AssertionError):
        STS2GameEnv(cli_dir=tmp_path, rewards={"REWARD_WINN": 4.0})


def test_upgrades_and_relics_pay_their_change_only(tmp_path):
    """SHAPING_UPGRADE_BONUS / SHAPING_RELIC_BONUS: a step earns what it added to the deck's upgrades and
    the relic bar; what the run (or a boss save) started with earns nothing."""
    from sts2_env.game.env import STS2GameEnv
    dll = tmp_path / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()
    env = STS2GameEnv(cli_dir=tmp_path, rewards={"SHAPING_UPGRADE_BONUS": 0.06, "SHAPING_RELIC_BONUS": 0.05})
    card = lambda up: {"id": "STRIKE", "upgraded": up}
    env._state = {"player": {"deck": [card(True), card(False)], "relics": [{"id": "A"}]}}
    start = env._build_worth()
    assert start == pytest.approx(0.06 + 0.05)
    env._state = {"player": {"deck": [card(True), card(True)], "relics": [{"id": "A"}, {"id": "B"}]}}
    assert env._build_worth() - start == pytest.approx(0.06 + 0.05)  # one Smith, one relic
    env._state["player"]["relics"].append({"id": "RELIC.FAKE_MANGO"})
    assert env._build_worth() - start == pytest.approx(0.06 + 0.05)  # the Fake Merchant's toys earn nothing
    env._prev_build = env._build_worth()
    env._state = {"decision": "game_over"}
    assert env._build_worth() == env._prev_build  # no player summary: nothing is taken back
    assert STS2GameEnv(cli_dir=tmp_path).R.SHAPING_UPGRADE_BONUS == 0.0  # off unless asked for


def test_hp_pays_its_change_and_a_lost_run_ends_at_zero(tmp_path):
    """SHAPING_HP_DELTA_WEIGHT / SHAPING_HP_CONCAVITY: a step earns the change in what the HP held is worth;
    a point counts more near death; a lost run gives all of it back, a won run keeps it."""
    from sts2_env.game.env import STS2GameEnv
    dll = tmp_path / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()
    env = STS2GameEnv(cli_dir=tmp_path, rewards={"SHAPING_HP_DELTA_WEIGHT": 0.3, "SHAPING_HP_CONCAVITY": 0.5, "SHAPING_ENEMY_DAMAGE_WEIGHT": 0.0})
    env._act, env._in_combat, env._prev_total_floor, env._prev_act_index, env._milestones = 1, False, 0, 0, 0.0
    env._final_boss_floors, env._max_hp0, env._prev_hp, env._floor_offset, env._act_floor = set(), 80, 0.0, 0, 0

    def at(hp, max_hp=80):
        env._state = {"player": {"hp": hp, "max_hp": max_hp}}
        return env._hp_worth()
    assert at(80) == pytest.approx(0.3) and at(0) == 0.0
    assert at(40) == pytest.approx(0.3 * (0.5 + 0.5 * 0.25))
    assert at(20) - at(10) > at(80) - at(70) > 0          # the same 10 HP: worth more near death
    assert at(80, 90) > at(80, 80)                        # more max HP at the same HP is not a loss
    env._prev_hp = at(80)
    at(56)
    lost_30 = env._shaping_bonus(False, False)            # a step that lost 30% of the HP
    assert lost_30 == pytest.approx(0.3 * ((0.7 + 0.5 * 0.21) - 1.0))
    env._state = {"decision": "rest_site"}
    assert env._shaping_bonus(False, False) == 0.0        # no player summary: no change
    at(56)
    assert env._shaping_bonus(True, False, lost=False) == 0.0   # won: what is left stays
    env._state = {"decision": "game_over"}
    assert lost_30 + env._shaping_bonus(True, False, lost=True) == pytest.approx(-0.3)  # lost: the run paid 0.3 in all
    assert STS2GameEnv(cli_dir=tmp_path).R.SHAPING_HP_DELTA_WEIGHT == 0.0  # off unless asked for


def test_route_summary_counts_rooms_to_the_boss():
    from sts2_env.game.env import route_summary
    m = {"rows": [[{"col": 0, "row": 1, "type": "Monster", "children": [{"col": 0, "row": 2}, {"col": 1, "row": 2}]}],
                  [{"col": 0, "row": 2, "type": "RestSite", "children": [{"col": 0, "row": 9}]},
                   {"col": 1, "row": 2, "type": "Elite", "children": [{"col": 0, "row": 9}]}]]}
    r = route_summary(m)
    assert r[(0, 1)]["Monster"] == (1, 1) and r[(0, 1)]["RestSite"] == (0, 1) and r[(0, 1)]["Elite"] == (0, 1)
    assert r[(0, 1)]["len"] == 2 and r[("here", 0, 1)]["len"] == 1  # the boss (row 9) is off the map: 0


def test_rooms_marked_by_fur_coat_reach_the_map_tokens():
    """12-28: every enemy there has 1 HP; the game shows the marks, the network was not told."""
    from sts2_env.game.entities import encode_entities, stat_rows
    from sts2_env.game.env import route_summary
    node = lambda c, r, kind, kids, **k: {"col": c, "row": r, "type": kind, "children": [{"col": a, "row": b} for a, b in kids], **k}
    r = route_summary({"rows": [[node(0, 1, "Monster", [(0, 2)], marked=True), node(1, 1, "Monster", [(0, 2), (1, 2)], marked=None)],
                                [node(0, 2, "Elite", [(0, 9)], marked=True), node(1, 2, "Monster", [(0, 9)])]]})
    assert (r[(0, 1)]["Marked"], r[(0, 1)]["here"]) == ((2, 2), 1) and (r[(1, 1)]["Marked"], r[(1, 1)]["here"]) == ((0, 1), 0)
    s = {"decision": "map_select", "context": {}, "player": {"hp": 50, "max_hp": 80}, "choices": [{"col": c, "row": 1, "type": "Monster"} for c in (0, 1)],
         "route_choices": {(c, 1): r[(c, 1)] for c in (0, 1)}}
    e = encode_entities(s, legal_actions(s))
    seen = [{n for n in ("mark:here", "mark:most", "mark:fewest") if set(stat_rows(n)) <= {int(x) for x in row}} for t, row in zip(e["tok_type"], e["tok_stat"]) if t == 10]
    assert seen == [{"mark:here", "mark:most", "mark:fewest"}, {"mark:most"}]


def test_a_selection_that_gives_cards_up_is_told_apart():
    """12-28: Toasty Mittens' "Choose a card to Exhaust" looked like Headbutt's "put a card on top of your Draw Pile"."""
    from sts2_env.game.entities import GIVES_UP, NUM3
    from sts2_env.game.env import PROMPTS
    s = {"decision": "card_select", "min_select": 1, "max_select": 1, "player": {"hp": 50, "max_hp": 80},
         "cards": [{"index": i, "id": f"CARD.{x}", "cost": 1, "type": "Attack"} for i, x in enumerate(["BASH", "STRIKE_IRONCLAD"])]}
    first = lambda p: encode_entities({**s, "select_purpose": p}, legal_actions(s))["tok_num3"].reshape(-1, NUM3)
    other = first(None)
    for purpose, slot in GIVES_UP.items():
        assert purpose in PROMPTS.values()
        diff = np.argwhere(first(purpose) != other)
        assert diff.tolist() == [[0, slot]] and other[0, slot] == 0  # one slot of the global token, nothing else: old weights act as before


def test_select_purpose_from_the_opening_choice():
    from sts2_env.game.env import select_purpose
    rest = {"decision": "rest_site", "options": [{"index": 1, "option_id": "SMITH"}]}
    event = {"decision": "event_choice", "options": [{"index": 0, "title": "Scissors", "description": "Remove 1 card from your Deck."}]}
    assert select_purpose(rest, {"action": "choose_option", "args": {"option_index": 1}}) == "upgrade"
    assert select_purpose(event, {"action": "choose_option", "args": {"option_index": 0}}) == "remove"
    assert select_purpose({"decision": "shop"}, {"action": "remove_card"}) == "remove"
    assert select_purpose({"decision": "combat_play"}, {"action": "play_card"}) is None


def test_mixed_log_softmax_keeps_a_floor_on_explore_rows():
    from sts2_env.game.entity_model import mixed_log_softmax
    logits = torch.tensor([[10.0, -10.0, -1e9], [10.0, -10.0, -1e9]])
    lp = mixed_log_softmax(logits, torch.tensor([1.0, 0.0]), 0.1)
    p = lp.exp()
    assert torch.allclose(p.sum(-1), torch.ones(2), atol=1e-5)
    assert p[0, 1] >= 0.05 - 1e-6 and p[1, 1] < 1e-6 and p[0, 2] < 1e-6  # floor eps/n on explore rows only


def test_two_chain_gae_folds_fights_into_the_out_of_combat_decision():
    import sys
    sys.path.insert(0, "scripts")
    from train_entity import _gae_two_chains
    C, O = True, False  # combat / out-of-combat decisions
    step = lambda o, r, v, done=False: {"combat": o, "reward": r, "value": v, "done": done}  # noqa: E731
    # map pick (ooc), a 3-step fight paying 1.0, rest site (ooc), a fight that ends the run with -1
    tr = [step(O, 0.0, 0.2), step(C, 0.5, 0.3), step(C, 0.0, 0.3), step(C, 0.5, 0.4),
          step(O, 0.0, 0.6), step(C, 0.0, 0.5), step(C, -1.0, 0.1, done=True)]
    _gae_two_chains({0: tr}, {0: 9.0}, gamma=1.0, lam=0.95, lam_ooc=1.0)
    assert tr[4]["ooc"] and abs(tr[4]["ret"] - (-1.0)) < 1e-6  # rest site: the run ended, no bootstrap
    assert abs(tr[0]["ret"] - (1.0 - 1.0)) < 1e-6  # map pick sees the fight AND what followed (lam_ooc 1)
    assert "ooc" not in tr[1]  # combat steps keep the per-step chain
    # --lam-pick 0: a pick is judged by what came until the next one and the value there; the value targets stay
    _gae_two_chains({0: tr}, {0: 9.0}, gamma=1.0, lam=0.95, lam_ooc=1.0, lam_pick=0.0)
    assert abs(tr[0]["adv"] - (1.0 + 0.6 - 0.2)) < 1e-6 and abs(tr[0]["ret"]) < 1e-6
    assert abs(tr[4]["adv"] - (-1.0 - 0.6)) < 1e-6 and abs(tr[4]["ret"] - (-1.0)) < 1e-6
    # --cut-fights: a fight's last step is judged by the value right behind it, the steps before it by lam from there
    ooc = [tr[0]["adv"], tr[4]["adv"]]
    _gae_two_chains({0: tr}, {0: 9.0}, gamma=1.0, lam=0.95, lam_ooc=1.0, lam_pick=0.0, cut=True)
    assert abs(tr[3]["adv"] - (0.5 + 0.6 - 0.4)) < 1e-6 and abs(tr[2]["adv"] - (0.1 + 0.95 * 0.7)) < 1e-6
    assert [tr[0]["adv"], tr[4]["adv"]] == ooc and abs(tr[5]["adv"] - (0.1 - 0.5 + 0.95 * -1.1)) < 1e-6
    # --lam-fight 0: a step in a fight is judged by the value of the next one; the value targets and the picks stay
    ret = [t["ret"] for t in tr]
    _gae_two_chains({0: tr}, {0: 9.0}, gamma=1.0, lam=0.95, lam_ooc=1.0, lam_pick=0.0, cut=True, lam_fight=0.0)
    assert [t["ret"] for t in tr] == ret and [tr[0]["adv"], tr[4]["adv"]] == ooc
    assert all(abs(tr[i]["adv"] - x) < 1e-6 for i, x in ((1, 0.5), (2, 0.1), (3, 0.7), (5, -0.4), (6, -1.1)))


def test_scaled_gives_each_room_the_same_size():
    """--norm-rooms: a last boss (scale 10) does not set the size for act 1; one group is the plain normalization; three steps lean on all."""
    from scripts.train_entity import _scaled

    torch.manual_seed(0)
    adv, place = torch.cat([torch.randn(5000) * 0.1 + 0.3, torch.randn(2000) * 10, torch.randn(3) * 0.01]), torch.tensor([0] * 5000 + [5] * 2000 + [2] * 3)
    x = _scaled(adv, place)
    for p in (0, 5):
        assert float(x[place == p].mean()) == pytest.approx(0, abs=1e-4) and 0.8 < float(x[place == p].std()) < 1.2
    assert float(x[place == 2].abs().max()) < 0.1
    assert torch.allclose(_scaled(adv, place * 0), (adv - adv.mean()) / (adv.std() + 1e-8), atol=1e-5)


def test_critic_judges_the_choices_and_teaches_the_own_value():
    """--critic: advantages as if the frozen network's values had been the actor's, its mean gap to the returns left out (apart in
    fights and outside); the value targets as without it. --critic-judge and --critic-teach mix the two."""
    import contextlib
    import copy
    from types import SimpleNamespace

    import numpy as np

    from scripts.train_entity import _critic_credit, _gae_two_chains

    def step(combat, reward, value, done=False):
        return {"combat": combat, "reward": reward, "value": value, "done": done}
    trajs = {3: [step(False, 0.0, 0.5), step(True, 0.1, 0.4), step(True, 0.2, 0.6), step(False, 0.0, 0.7)],
             5: [step(True, 1.0, 0.1, done=True), step(False, 0.3, 0.2)]}
    last = {3: 0.9, 5: 0.3}
    credit = lambda tr, end: _gae_two_chains(tr, end, 1.0, 0.9, 0.9)  # noqa: E731
    get = lambda data, k: np.array([t[k] for t in data])  # noqa: E731
    theirs, ooc = np.array([1.0, 2.0, 1.5, 1.2, 0.8, -0.4]), np.array([True, False, False, True, False, True])
    plain = credit(copy.deepcopy(trajs), last)
    ret, adv, v = get(plain, "ret"), get(plain, "adv"), theirs.copy()
    for g in (ooc, ~ooc):
        v[g] -= (v[g] - ret[g]).mean()
    judged = copy.deepcopy(trajs)
    for t, x in zip([t for tr in judged.values() for t in tr], v):
        t["value"] = x
    want = get(credit(judged, {3: 0.9 + v[3] - 0.7, 5: 0.3 + v[5] - 0.2}), "adv")
    obs = SimpleNamespace(batch=lambda part: part, n_tok=np.full(6, 10))
    critic = lambda part: (None, torch.tensor(theirs[part]))  # noqa: E731
    for judge, teach in ((1.0, 0.0), (0.0, 0.75), (0.5, 0.5)):
        data, log = _critic_credit(critic, copy.deepcopy(trajs), last, obs, contextlib.nullcontext(), credit, judge, teach)
        assert get(data, "adv") == pytest.approx(judge * want + (1 - judge) * adv)
        assert get(data, "ret") == pytest.approx((1 - teach) * ret + teach * v)
        assert get(data, "value").tolist() == [0.5, 0.4, 0.6, 0.7, 0.1, 0.2] and log["critic_gap_ooc"] == pytest.approx((theirs - ret)[ooc].mean())


def test_a_team_plays_the_mean_of_its_networks(tmp_path):
    from scripts.train_entity import load
    b = collate([encode_entities(s, legal_actions(s)) for s in json.loads(json.dumps(list(STATES.values())))])
    out = []
    for i in range(2):
        torch.manual_seed(i)
        m = EntityPolicy(**SIZES["student"]).eval()
        torch.save({"config": m.config, "state": m.state_dict()}, tmp_path / f"{i}.pt")
        out.append(m(b))
    (la, va), (lb, vb) = ((torch.log_softmax(x[0], -1), x[1]) for x in out)
    team = load(f"{tmp_path / '0.pt'}+{tmp_path / '1.pt'}").eval()
    logits, value = team(b)
    ok = b["cand_mask"]
    assert torch.allclose(logits[ok], ((la + lb) / 2)[ok]) and torch.allclose(value, (va + vb) / 2) and not torch.isnan(logits).any()
    assert (torch.softmax(logits, -1)[~ok & ok.any(-1, keepdim=True)] == 0).all() and team.config == m.config and team.alive_bias is team.nets[0].alive_bias


def test_the_gain_head_learns_the_rise_behind_each_pick_and_credits_only_the_difference():
    """--pick-gain: every pick at a shop is followed by a value 0.3 higher, at a card reward by 0.2 lower (the value's own
    disagreement between two screens), two picks by 0.1 more. The head learns it all; the advantage left is the 0.1."""
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, "scripts")
    from train_entity import _ppo_update
    torch.manual_seed(0)
    e, reward = (encode_entities({**s, "card_removal_cost": None}, legal_actions(s))  # (what it learns in 80 steps hangs on the exact input)
                 for s in (json.loads(json.dumps(STATES[k])) for k in ("shop", "card_reward")))
    old = EntityPolicy(**SIZES["student"])
    model = EntityPolicy(**SIZES["student"], gain=True)
    model.load_state_dict(old.state_dict())  # a checkpoint without the head: same play, no gain expected of anything
    with torch.no_grad():
        logits, _, g = model(collate([e]), gains=True)
        assert torch.equal(logits, old(collate([e]))[0]) and not g.any()
        lp = [torch.log_softmax(model(collate([x]))[0][0], -1) for x in (e, reward)]
    data = [{"obs": x, "k": i, "logp": float(q[i]), "ooc": True, "adv": rise + 0.1 * (i in (1, 2)), "ret": 0.0}
            for x, q, rise in ((e, lp[0], 0.3), (reward, lp[1], -0.2)) for i in range(len(q))] * 2
    a = SimpleNamespace(epochs=1, minibatch=len(data), clip=0.2, vf_coef=0.5, ent_coef=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = _ppo_update(model, opt, data, a, "cpu", None)
    assert abs(first["ev_mix"]) < 1e-5 and first["adv_ooc"] > 0.2
    for _ in range(80):
        r = _ppo_update(model, opt, data, a, "cpu", None)
    assert r["ev_mix"] > 0.95 and r["ev_pick"] > 0.95 and r["adv_ooc"] < 0.05
    with torch.no_grad():
        logits, _, g = model(collate([e]), gains=True)
    assert abs(float(g[0, 1]) - 0.4) < 0.03 and abs(float(g[0, 0]) - 0.3) < 0.03  # the head tells the picks apart
    assert float(torch.log_softmax(logits[0], -1)[1]) > float(lp[0][1])  # and the policy moved to the better one
    # --pick-all: the third pick is never played from now on. It still gains: the head knows that it is one of the better two.
    import copy
    third = lambda m, x: float(torch.softmax(m(collate([x]))[0][0], -1)[2].detach())  # noqa: E731
    with torch.no_grad():
        model.score[2].weight.zero_()  # an even policy again
        lp = [torch.log_softmax(model(collate([x]))[0][0], -1) for x in (e, reward)]
    data = [{"obs": x, "k": 0, "logp": float(q[0]), "ooc": True, "adv": rise, "ret": 0.0} for x, q, rise in ((e, lp[0], 0.3), (reward, lp[1], -0.2))] * 8
    rose = {}
    data += [{**data[i], "k": 1, "logp": float(lp[i][1]), "adv": data[i]["adv"] + 0.1} for i in range(2)]  # (how far to trust the head is read off the picks)
    for every in (False, True):
        m = copy.deepcopy(model)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        for _ in range(10):
            _ppo_update(m, opt, data, SimpleNamespace(epochs=1, minibatch=18, clip=0.2, vf_coef=0.5, ent_coef=0.0, pick_all=every), "cpu", None)
        rose[every] = min(third(m, x) - third(model, x) for x in (e, reward))
    assert rose[True] > 0.003 > rose[False], rose


def test_ooc_weight_scales_the_whole_lesson_outside_fights_and_nothing_else(monkeypatch):
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, "scripts")
    from train_entity import _ppo_update
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: None)
    for name, outside in (("shop", True), ("combat_multi", False)):
        s = json.loads(json.dumps(STATES[name]))
        e, moved = encode_entities(s, legal_actions(s)), []
        for weight in (1.0, 3.0):
            torch.manual_seed(0)
            model = EntityPolicy(**SIZES["student"])
            before = [p.detach().clone() for p in model.parameters()]
            lp = torch.log_softmax(model(collate([e]))[0][0], -1).detach()
            data = [{"obs": e, "k": i, "logp": float(q), "ooc": outside, "adv": float(i), "ret": 0.0} for i, q in enumerate(lp)]
            _ppo_update(model, torch.optim.SGD(model.parameters(), lr=1e-3), data, SimpleNamespace(
                epochs=1, minibatch=len(data), clip=0.2, vf_coef=0.0, ent_coef=0.5, ent_coef_ooc=0.7, ooc_weight=weight), "cpu", None)
            moved.append(torch.cat([(p.detach() - q).flatten() for p, q in zip(model.parameters(), before)]))
        want = moved[0] * (3 if outside else 1)
        assert moved[0].norm() > 0 and (moved[1] - want).norm() < 1e-3 * want.norm(), name


def test_boss_labels_per_act_and_unfinished_tail():
    import sys
    sys.path.insert(0, "scripts")
    from train_entity import _boss_labels
    st = lambda act, ep=None: {"act": act, "ep": ep}  # noqa: E731
    # run 1 dies in act 1 (0-based); run 2 is still going when the rollout ends
    tr = [st(0), st(1), st(1, {"act": 1, "player_won": False}), st(0)]
    _boss_labels({0: tr})
    assert [t["boss"] for t in tr] == [1.0, 0.0, 0.0, -1.0]


def test_ooc_value_head_starts_as_a_copy_of_the_value_head():
    m = EntityPolicy()
    old = {k: v for k, v in m.state_dict().items() if not k.startswith(("value_ooc.", "boss_head."))}
    m2 = EntityPolicy()
    missing, _ = m2.load_state_dict(old, strict=False)
    assert all(k.startswith("boss_head.") for k in missing)
    for k, v in m.value.state_dict().items():
        assert torch.equal(m2.value_ooc.state_dict()[k], v)


def test_shop_card_removal_survives_a_full_shop():
    items = [{"index": k, "cost": 10} for k in range(7)]
    state = {"decision": "shop", "cards": items, "relics": items[:3], "potions": items[:3],
             "card_removal_cost": 75, "player": {"gold": 999}}
    acts = [c.get("action") for c in legal_actions(state).values()]
    assert "remove_card" in acts and acts.count("buy_potion") == 3  # nothing cut at the shop's 10 slots


def test_map_offers_every_node_of_a_wide_first_row():
    state = {"decision": "map_select", "choices": [{"col": c, "row": 0} for c in range(7)]}
    assert len(legal_actions(state)) == 7


def test_combat_card_select_shows_the_card_that_opened_it():
    from sts2_env.game.entities import encode_entities
    s = {"decision": "card_select", "cards": [{"index": 0, "id": "STRIKE_IRONCLAD"}], "min_select": 1,
         "max_select": 1, "player": {}, "context": {}}
    n0 = len(encode_entities(s, legal_actions(s))["tok_type"])
    n1 = len(encode_entities({**s, "select_opener": "ARMAMENTS"}, legal_actions(s))["tok_type"])
    assert n1 == n0 + 1


def test_a_card_choice_in_a_fight_shows_the_fight_and_is_one_of_its_decisions():
    from sts2_env.game.entity_model import in_fight
    from sts2_env.game.rollout_worker import is_combat
    fight = STATES["combat_multi"]
    choice = {"decision": "card_select", "cards": [{"index": 0, "id": "CARD.BASH"}], "min_select": 0, "max_select": 1,
              "player": fight["player"], "context": fight["context"]}
    blind, seeing = (encode_entities(s, legal_actions(s)) for s in (choice, {**fight, **choice}))
    assert (seeing["tok_type"] == T["enemy"]).sum() == 2 and (seeing["tok_type"] == T["hand"]).sum() == len(fight["hand"])
    assert (is_combat(blind), is_combat(seeing)) == (False, True)
    b = collate([blind, seeing])
    assert in_fight(b).tolist() == [False, True]
    m = EntityPolicy().eval()
    with torch.no_grad():
        before = m(b)[1]
        m.value[-1].bias += 5.0  # the fights' value head
        assert (m(b)[1] - before).round().tolist() == [0.0, 5.0]


def test_a_choice_names_the_card_or_the_potion_that_opened_it():
    from sts2_env.game.env import STS2GameEnv
    env = object.__new__(STS2GameEnv)
    env._state = {"decision": "combat_play", "hand": [{"index": 0, "id": "CARD.STRIKE"}, {"index": 1, "id": "CARD.HEADBUTT"}],
                  "player": {"potions": [{"index": 2, "id": "POTION.GAMBLERS_BREW"}]}}
    env._client = type("Engine", (), {"request": lambda self, cmd: {"decision": "card_select"}})()
    env._auto_resolve, env._set_state = lambda r: r, lambda s: None
    for action, args, asks in (("play_card", {"card_index": 1}, "CARD.HEADBUTT"), ("use_potion", {"potion_index": 2}, "POTION.GAMBLERS_BREW"),
                               ("end_turn", {}, None)):
        env._send({"action": action, "args": args})
        assert env._opener == asks


def test_boss_saves_scored_by_boss_head(tmp_path):
    import pickle
    import sys
    sys.path.insert(0, "scripts")
    from train_entity import score_boss_saves
    s = {"decision": "map_select", "choices": [{"col": 0, "row": 1, "type": "Boss"}], "player": {}, "context": {}}
    e = encode_entities(s, legal_actions(s))
    for name in ("1_a1_f16", "2_a2_f33"):
        (tmp_path / f"{name}.save").write_bytes(b"x")
        pickle.dump(e, open(tmp_path / f"{name}.obs", "wb"))
    (tmp_path / "3_a3_f49.obs").write_bytes(b"")  # its save was trimmed: ignored
    assert score_boss_saves(EntityPolicy(), str(tmp_path), "cpu") == 2
    p = json.load(open(tmp_path / "learn.json"))
    assert set(p) == {"1_a1_f16.save", "2_a2_f33.save"} and all(0 < v < 1 for v in p.values())


def test_survival_columns_count_kills_block_and_cards_in_hand():
    from sts2_env.game.entities import encode_entities
    s = {"decision": "combat_play", "energy": 3, "player": {"hp": 10, "max_hp": 80, "block": 0}, "context": {},
         "enemies": [{"index": 0, "hp": 5, "max_hp": 40, "intents": [{"type": "Attack", "damage": 8}]},
                     {"index": 1, "hp": 30, "max_hp": 40, "intents": [{"type": "Attack", "damage": 4}]}],
         "hand": [{"index": 0, "id": "CARD.STRIKE_IRONCLAD", "can_play": True, "target_type": "AnyEnemy", "cost": 1,
                   "stats": {"damage": 6}, "damage_by_target": [{"target_index": 0, "damage": 6}, {"target_index": 1, "damage": 6}]},
                  {"index": 1, "id": "CARD.BURN", "can_play": False, "type": "Status", "stats": {"damage": 2}}]}
    legal = legal_actions(s)
    e = encode_entities(s, legal)
    by = {str(legal[int(a)].get("args")): e["cand_num"][k] for k, a in enumerate(e["cand_action"])}
    end = by[str(None)]
    assert abs(end[8] * 30 - 14) < 1e-5 and end[9] == 1  # 8 + 4 + Burn 2 >= 10 HP
    kill = by[str({"card_index": 0, "target_index": 0})]
    assert abs(kill[8] * 30 - 6) < 1e-5 and kill[9] == 0  # the first enemy dies: 4 + Burn 2


def _forecasts(s):
    from sts2_env.game.entities import encode_entities
    legal = legal_actions(s)
    e = encode_entities(s, legal)
    return {(legal[int(a)].get("args") or {}).get("card_index", "end"): e["cand_num"][k] for k, a in enumerate(e["cand_action"])}


def test_forecast_counts_strikes_calculated_block_and_the_end_of_the_turn():
    """12-23: Twin Strike was announced with one strike, a turn with Plating ended with too much damage."""
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player_powers": [{"name": "Plating", "amount": 4}],
         "player": {"hp": 50, "max_hp": 80, "block": 0, "relics": [{"id": "RELIC.ORICHALCUM", "name": "Orichalcum", "vars": {"Block": 6}}]},
         "enemies": [{"index": 0, "hp": 15, "max_hp": 40, "intents": [{"type": "Attack", "damage": 10, "hits": 2, "total_damage": 20}]}],
         "hand": [{"index": 0, "id": "CARD.TWIN_STRIKE", "can_play": True, "type": "Attack", "target_type": "AnyEnemy", "cost": 1, "stats": {"damage": 8},
                   "damage_by_target": [{"target_index": 0, "damage": 8, "repeat": 2, "total_damage": 16}]},
                  {"index": 1, "id": "CARD.STACK", "can_play": True, "type": "Skill", "target_type": "Self", "cost": 1, "stats": {"calculatedblock": 12}},
                  {"index": 2, "id": "CARD.UPPERCUT", "can_play": True, "type": "Attack", "target_type": "AnyEnemy", "cost": 2, "stats": {"damage": 13, "power": 1},
                   "damage_by_target": [{"target_index": 0, "damage": 13}]},
                  {"index": 3, "id": "CARD.WHIRLWIND", "can_play": True, "type": "Attack", "target_type": "AllEnemies", "cost": 0, "stats": {"damage": 5},
                   "damage_by_target": [{"target_index": 0, "damage": 5, "repeat": 0, "total_damage": 0}]}]}
    f = _forecasts(s)
    lost = {k: round(float(v[8]) * 30, 3) for k, v in f.items()}
    assert lost["end"] == 10  # 20 - Plating 4 - Orichalcum 6
    assert f[0][1] == 1 and abs(f[0][0] * 30 - 15) < 1e-5 and lost[0] == 0  # two strikes kill
    assert abs(f[1][3] * 30 - 10) < 1e-5 and abs(f[1][4] * 30 - 2) < 1e-5 and lost[1] == 4  # block: no Orichalcum any more
    assert f[2][1] == 0 and lost[2] == 4  # Weak: 7 + 7 - 10
    assert f[3][0] == 0 and f[3][1] == 0  # no energy left for a strike


def test_forecast_counts_block_that_depends_on_the_turn():
    """12-28: Evil Eye blocks twice once a card was exhausted this turn (the game's gold rim); Rage blocks for every Attack;
    Fisticuffs' block is a card's block: Dexterity and Frail change it."""
    skill = {"id": "CARD.EVIL_EYE", "can_play": True, "type": "Skill", "target_type": "Self", "cost": 1}
    hit = {"can_play": True, "type": "Attack", "target_type": "AnyEnemy", "cost": 1, "damage_by_target": [{"target_index": 0, "damage": 7}]}
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player": {"hp": 50, "max_hp": 80, "block": 0},
         "player_powers": [{"name": "Rage", "amount": 3}, {"name": "Dexterity", "amount": 2}, {"name": "Frail", "amount": 1}],
         "enemies": [{"index": 0, "hp": 40, "max_hp": 40, "intents": [{"type": "Attack", "damage": 30}]}],
         "hand": [{"index": 0, **skill, "stats": {"block": 7}}, {"index": 1, **skill, "stats": {"golden": 1, "block": 7}},
                  {"index": 2, "id": "CARD.BASH", **hit, "stats": {"damage": 7}}, {"index": 3, "id": "CARD.FISTICUFFS", **hit, "stats": {"damage": 7}}]}
    assert [round(float(_forecasts(s)[i][3]) * 30, 3) for i in range(4)] == [7, 14, 3, 9.75]


def test_forecast_counts_the_block_of_relics_and_feel_no_pain():
    """12-28: five relics made 84% of the wrong forecasts of block."""
    relic = lambda n, block, **k: {"id": "RELIC." + n, "name": n, "vars": {"Block": block}, **k}
    card = lambda i, n, kind, cost, **k: {"index": i, "id": "CARD." + n, "can_play": True, "type": kind, "target_type": "Self", "cost": cost, **k}
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player_powers": [{"name": "Feel No Pain", "amount": 4}],
         "player": {"hp": 50, "max_hp": 80, "block": 0, "relics": [relic("DAUGHTER_OF_THE_WIND", 1), relic("ORNAMENTAL_FAN", 4, counter=1), relic("TUNING_FORK", 7, counter=9),
                                                                   relic("INTIMIDATING_HELMET", 4), relic("PERMAFROST", 7)]},
         "enemies": [{"index": 0, "hp": 40, "max_hp": 40, "intents": [{"type": "Attack", "damage": 90}]}],
         "hand": [card(0, "BASH", "Attack", 2), card(1, "ANGER", "Attack", 0, stats={"replays": 1}), card(2, "TREMBLE", "Skill", 1, keywords=["Exhaust"]),
                  card(3, "INFLAME", "Power", 1), card(4, "SECOND_WIND", "Skill", 1, stats={"block": 5})]}
    block = lambda: [round(float(_forecasts(s)[i][3]) * 30, 3) for i in range(5)]
    assert block() == [1 + 4, 2 + 4, 7 + 4, 7, 7 + 2 * 5 + 2 * 4]  # Bash; Anger twice: the third Attack; the tenth Skill, exhausted; the first Power; two cards exhausted
    s["player"]["relics"][4]["used"] = True
    assert block()[3] == 0
    s["player_powers"].append({"name": "Corruption", "amount": 1})  # it exhausts every Skill, once
    assert block()[2] == 7 + 4 and block()[4] == 7 + 2 * 5 + 3 * 4 and block()[0] == 1 + 4


def test_hp_taken_at_the_start_of_the_next_turn_is_told_and_foretold():
    """12-28: Crimson Mantle (25% of the final decks) takes HP before the next move: the loss foretold was too small in 210 of 256 turns."""
    from sts2_env.game.entities import encode_entities, stat_rows
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player_powers": [{"name": "Crimson Mantle", "amount": 14, "costs": 2}],
         "player": {"hp": 12, "max_hp": 80, "block": 0}, "hand": [], "enemies": [{"index": 0, "hp": 40, "max_hp": 40, "intents": [{"type": "Attack", "damage": 10}]}]}
    end = _forecasts(s)["end"]
    assert round(float(end[8]) * 30, 3) == 12 and end[9] == 1  # 10 and 2: dead
    assert set(stat_rows("power:costs")) <= {int(r) for r in encode_entities(s, legal_actions(s))["tok_stat"].ravel()}


def test_a_card_that_wins_the_fight_costs_only_what_it_takes_itself():
    """No turn ends after the last enemy's death: neither the Burn in hand nor Crimson Mantle takes anything any more (12-29)."""
    hit = [{"target_index": 0, "damage": 9}]
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player_powers": [{"name": "Crimson Mantle", "amount": 14, "costs": 2}], "player": {"hp": 3, "max_hp": 80, "block": 0},
         "hand": [{"index": 0, "id": "CARD.HEMOKINESIS", "type": "Attack", "cost": 1, "can_play": True, "target_type": "AllEnemies", "stats": {"hploss": 2}, "damage_by_target": hit},
                  {"index": 1, "id": "CARD.BURN", "type": "Status", "cost": -1, "can_play": False, "stats": {"damage": 2}}],
         "enemies": [{"index": 0, "hp": 9, "max_hp": 40, "intents": []}]}

    def lost():
        f = _forecasts(s)[0]
        return round(float(f[8]) * 30, 3), float(f[9])
    assert lost() == (2, 0)
    minion = {"index": 1, "hp": 20, "max_hp": 20, "intents": [{"type": "Attack", "damage": 5}], "powers": [{"name": "Minion", "amount": 1}]}
    s["enemies"].append(minion)  # it falls with its master
    assert lost() == (2, 0)
    minion["powers"] = []
    assert lost() == (2 + 2 + 5 + 2, 1)
    s["enemies"].pop()
    s["enemies"][0]["powers"] = [{"name": "Adaptable", "amount": 1}]  # it comes back
    assert lost() == (2 + 2 + 2, 1)


def test_an_event_option_points_at_what_its_text_names():
    """The relics of a trade, the card the bridge takes, the potion that is given up: drawn for the run, so the option's key does not tell."""
    from sts2_env.game.entities import _OFF, TYPES, hid, stat_rows
    deck = [{"id": "CARD.BASH"}, {"id": "CARD.STRIKE"}, {"id": "CARD.STRIKE"}, {"id": "CARD.STRIKE", "upgraded": True}]
    player = {"deck": deck, "relics": [{"id": "RELIC.ANCHOR"}, {"id": "RELIC.LANTERN"}], "potions": [{"index": 0, "id": "POTION.FIRE_POTION"}, {"index": 2, "id": "POTION.BLOCK_POTION"}]}

    def page(*options):
        state = {"decision": "event_choice", "player": player, "options": [{"index": i, **o} for i, o in enumerate(options)]}
        e = encode_entities(state, {i: {"action": "choose_option", "args": {"option_index": i}} for i in range(len(options))})
        def what(j):
            return None if j < 0 else (TYPES[e["tok_type"][j]], int(e["tok_id"][j]), float(e["tok_num"][j][_OFF["relic"] + 1]) if TYPES[e["tok_type"][j]] == "relic" else None, j)
        return e, [(what(s), what(t)) for s, t in zip(e["cand_src"], e["cand_tgt"])]
    of = lambda kind, key: (kind, hid(key))
    e, ways = page({"text_key": "RELIC_TRADER.pages.INITIAL.options.TOP", "names": ["RELIC.LANTERN", "CARD.SHIV", "RELIC.VAJRA", "POWER.X"]},
                   {"text_key": "RELIC_TRADER.pages.INITIAL.options.MIDDLE", "names": ["RELIC.ANCHOR", "RELIC.KUNAI"]})
    assert [(s[:2], t[:3]) for s, t in ways] == [(of("relic", "RELIC.LANTERN"), (*of("relic", "RELIC.VAJRA"), 1.0)), (of("relic", "RELIC.ANCHOR"), (*of("relic", "RELIC.KUNAI"), 1.0))]
    e, ways = page({"text_key": "SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME", "names": [3]}, {"text_key": "SLIPPERY_BRIDGE.pages.INITIAL.options.HOLD_ON_0"})
    assert ways[0][0][0] == "option" and ways[0][1][:2] == of("deck", "CARD.STRIKE") and e["tok_num"][ways[0][1][3]][_OFF["deck"] + 1] == 1.0  # the upgraded one
    assert ways[1][0][0] == "option" and ways[1][1] is None
    e, ways = page({"text_key": "THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION", "names": ["POTION.BLOCK_POTION", "CARD.SHIV"], "gives": "Power"},
                   {"text_key": "MUSEUM_OF_TORTURE.pages.DISPLAY.options.TAKE", "names": ["RELIC.THUMBSCREW"]}, {"text_key": "RELIC_TRADER.X", "names": ["CARD.SHIV"]})
    assert [t and t[:2] for _, t in ways] == [of("potion", "POTION.BLOCK_POTION"), of("relic", "RELIC.THUMBSCREW"), None]
    assert stat_rows("gives:Power")[0] in e["tok_stat"][ways[0][0][3]] and not e["tok_stat"][ways[1][0][3]].any()
    old = page({"text_key": "LOST_WISP.pages.INITIAL.options.CLAIM"})[0]  # an event that is the same in every run: nothing new
    new = page({"text_key": "LOST_WISP.pages.INITIAL.options.CLAIM", "names": ["RELIC.LOST_WISP", "CARD.DECAY"]})[0]
    assert all(np.array_equal(old[k], new[k]) for k in old)


def test_the_shop_tells_the_price_of_a_removal_and_a_bundle_its_cards():
    from sts2_env.game.entities import TYPES, hid, stat_rows
    shop = {"decision": "shop", "player": {}, "card_removal_cost": 125}
    e = encode_entities(shop, {0: {"action": "remove_card"}})
    assert e["tok_stat"][0][:2].tolist() == list(stat_rows("shop:removal")) and e["tok_stat_val"][0][:2].tolist() == [1.25, 1.25]
    assert not encode_entities({**shop, "card_removal_cost": None}, {})["tok_stat"].any()
    cards = [["CARD.ANGER", "CARD.CLASH", "CARD.UPPERCUT"], ["CARD.HAVOC", "CARD.FLEX", "CARD.SHOCKWAVE"]]
    e = encode_entities({"decision": "bundle_select", "player": {}, "bundles": [{"index": i, "cards": [{"id": c} for c in b]} for i, b in enumerate(cards)]},
                        {i: {"action": "select_bundle", "args": {"bundle_index": i}} for i in range(2)})
    for i, b in enumerate(cards):
        s, t = e["cand_src"][i], e["cand_tgt"][i]
        assert TYPES[e["tok_type"][s]] == "option" and TYPES[e["tok_type"][t]] == "offer" and e["tok_id"][t] == hid(b[-1])
        assert [int(x) for x, slot in zip(e["tok_id"], e["tok_slot"]) if slot == i + 1] == [hid("bundle"), *map(hid, b)]


def test_wuppy_takes_the_attacks_and_beating_remnant_caps_the_loss():
    """12-28: "you lose 13" was told where Wuppy took it all, and "that kills you" at 25 HP where 20 was the most that could be lost."""
    defend = {"index": 0, "id": "CARD.DEFEND_IRONCLAD", "type": "Skill", "cost": 1, "can_play": True, "target_type": "Self", "stats": {"block": 5}}
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player_powers": [{"name": "Crimson Mantle", "amount": 8, "costs": 1}], "hand": [defend],
         "player": {"hp": 25, "max_hp": 80, "block": 3, "relics": [{"id": "RELIC.WUPPY", "vars": {"MaxHp": 30, "CurrentHp": 12}}]},
         "enemies": [{"index": 0, "hp": 40, "max_hp": 40, "intents": [{"type": "Attack", "damage": 10, "hits": 4}]}]}
    told = lambda: {k: (round(float(v[8]) * 30, 3), float(v[9])) for k, v in _forecasts(s).items()}
    assert told() == {"end": (26, 1), 0: (21, 0)}  # 40 - 12 - 3 and 1; 5 less with the card
    s["player"]["relics"].append({"id": "RELIC.BEATING_REMNANT", "counter": 14})
    assert told() == {"end": (15, 0), 0: (15, 0)}  # 14 are left of the 20, and 1 when the next turn starts


def test_forecast_and_tokens_count_a_card_that_is_carried_out_twice():
    """12-24: a Strike after Soldier's Stew was announced with 6 damage and did 12, and nothing in its token said why."""
    from sts2_env.game.entities import encode_entities, stat_rows
    skill = {"can_play": True, "type": "Skill", "target_type": "Self", "cost": 1}
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player_powers": [], "player": {"hp": 50, "max_hp": 80, "block": 0},
         "enemies": [{"index": 0, "hp": 40, "max_hp": 40, "intents": [{"type": "Attack", "damage": 30}]}],
         "hand": [{"index": 0, "id": "CARD.STRIKE_IRONCLAD", "can_play": True, "type": "Attack", "target_type": "AnyEnemy", "cost": 1,
                   "keywords": list("abcdef"), "rarity": "Basic", "stats": {"replays": 1, "damage": 6, "x": 1, "y": 1},
                   "damage_by_target": [{"target_index": 0, "damage": 6, "repeat": 2, "total_damage": 12}]},
                  {"index": 1, "id": "CARD.DEFEND_IRONCLAD", **skill, "stats": {"replays": 1, "block": 5}},
                  {"index": 2, "id": "CARD.BLOODLETTING", **skill, "stats": {"replays": 1, "hploss": 3}},
                  {"index": 3, "id": "CARD.SECOND_WIND", **skill, "stats": {"replays": 1, "block": 5}}]}
    f = _forecasts(s)
    assert round(float(f[0][0]) * 30) == 12
    assert round(float(f[1][3]) * 30) == 10 and round(float(f[1][8]) * 30) == 20
    assert round(float(f[2][8]) * 30) == 36
    assert round(float(f[3][3]) * 30) == 10  # for each of the two other cards that are no attack, the second time for none
    e = encode_entities(s, legal_actions(s))
    assert [set(stat_rows("stat:replays")) <= {int(r) for r in row} for t, row in zip(e["tok_type"], e["tok_stat"]) if t == 2] == [True] * 4


def test_cards_known_to_be_next_are_marked_on_their_deck_token():
    """12-24: after Headbutt a player knows the next card drawn; the network was not told."""
    from sts2_env.game.entities import TOP, encode_entities, hid
    card = lambda n, **k: {"id": "CARD." + n, "type": "Attack", **k}
    s = {"decision": "combat_play", "energy": 3, "context": {}, "player_powers": [], "enemies": [], "hand": [],
         "player": {"hp": 50, "max_hp": 80, "deck": [card("BASH"), card("ANGER"), card("STRIKE_IRONCLAD")]},
         "draw_pile": [card("ANGER"), card("BASH"), card("SLIMED"), card("STRIKE_IRONCLAD")], "discard_pile": [], "exhaust_pile": []}
    marks = lambda: {int(i): round(float(x[TOP]), 3) for t, i, x in zip(e["tok_type"], e["tok_id"], e["tok_num3"]) if t == 3 and x[TOP]}
    e = encode_entities(s, legal_actions(s))
    assert marks() == {}
    s["known_top"] = [card("BASH"), card("SLIMED"), card("BASH")]
    e = encode_entities(s, legal_actions(s))
    assert marks() == {hid("CARD.BASH"): 1.0, hid("CARD.SLIMED"): 0.5}


def test_relic_counters_and_shown_power_numbers_reach_the_tokens():
    from sts2_env.game.entities import encode_entities, stat_rows
    s = {"decision": "combat_play", "energy": 3, "context": {}, "hand": [], "player_powers": [],
         "player": {"hp": 50, "max_hp": 80, "relics": [{"id": "RELIC.PEN_NIB", "name": "Pen Nib", "vars": None, "counter": 9, "status": "Active"}]},
         "enemies": [{"index": 0, "hp": 15, "max_hp": 40, "powers": [{"name": "Slow", "amount": 1, "shown": 20}]}]}
    seen = {int(r) for r in encode_entities(s, legal_actions(s))["tok_stat"].ravel()}
    assert all(set(stat_rows(n)) <= seen for n in ("relic:counter", "relic:active", "power:shown"))


def test_old_checkpoint_loads_with_new_candidate_columns():
    from sts2_env.game.entities import CAND_DIM
    m = EntityPolicy()
    old = dict(m.state_dict())
    old["cand_num.weight"] = old["cand_num.weight"][:, :8]
    m2 = EntityPolicy()
    m2.load_state_dict(old)
    assert m2.cand_num.weight.shape[1] == CAND_DIM and not m2.cand_num.weight[:, 8:].any()


def test_style_tracker_splits_back_to_back_boss_fights():
    """Ascension 10's two final bosses come with no screen between them: two combat records, not one."""
    import sys
    sys.path.insert(0, "scripts")
    from battle_log import StyleTracker

    def combat(floor, hp, enemy_hp, rnd=1):
        return {"decision": "combat_play", "round": rnd, "context": {"room_type": "Boss", "boss": {"id": "B"}},
                "player": {"hp": hp, "max_hp": 80, "deck": [], "relics": []},
                "enemies": [{"hp": enemy_hp, "max_hp": 300}]}
    t = StyleTracker()
    t.see(combat(48, 80, 300), {"action": "end_turn"}, 48)
    t.see(combat(48, 60, 100, rnd=2), {"action": "play_card"}, 48)
    t.see(combat(49, 55, 400), {"action": "end_turn"}, 49)      # the first boss fell, the second is up
    out = t.result({"player": {"hp": 0}}, won_run=False)
    assert [(c["floor"], c["won"]) for c in out["combats"]] == [(48, True), (49, False)]
    assert out["combats"][0]["hp_lost"] == 25 and len(out["decks"]) == 2


def test_keep_alive_flags_mark_elite_smith_and_removal():
    """cand_flag = 1 + index in KEEP_ALIVE on an Elite node, Smith and card removal, when another choice
    stands beside them and (Elite, Smith) the player has the HP; train_entity --floor holds those open."""
    from sts2_env.game.entities import KEEP_ALIVE
    flags = lambda s: encode_entities(s, legal_actions(s))["cand_flag"].tolist()
    elite, smith, remove = (1 + KEEP_ALIVE.index(k) for k in ("elite", "smith", "remove"))
    m = json.loads(json.dumps(STATES["map_select"]))
    m["choices"][0]["type"] = "Elite"
    m["player"] = {**(m.get("player") or {}), "hp": 60, "max_hp": 80}
    assert sorted(flags(m)) == [0] * (len(m["choices"]) - 1) + [elite]
    assert not any(flags({**m, "player": {**m["player"], "hp": 30}}))  # not at low HP
    assert not any(flags({**m, "choices": m["choices"][:1]}))            # the only way on: nothing to hold open
    r = json.loads(json.dumps(STATES["rest_site"]))
    r["player"] = {**(r.get("player") or {}), "hp": 60, "max_hp": 80}
    assert sorted(flags(r)) == [0, smith]
    assert not any(flags({**r, "player": {**r["player"], "hp": 80}}))  # full HP: Rest is not offered, Smith is the only choice
    assert not any(flags({**r, "player": {**r["player"], "hp": 20}}))
    s = json.loads(json.dumps(STATES["shop"]))
    s["player"] = {**(s.get("player") or {}), "gold": 999}
    assert flags(s).count(remove) == 1 and collate([encode_entities(s, legal_actions(s))])["cand_flag"].max() == remove


def test_every_option_of_an_event_page_is_held_open():
    """KEEP_ALIVE "event" (--keep-event): all options where there is a choice."""
    from sts2_env.game.entities import KEEP_ALIVE
    page = lambda n: {"decision": "event_choice", "event_name": "Reflections", "player": {"hp": 50, "max_hp": 80},
                      "options": [{"index": i, "title": f"Option {i}", "text_key": f"REFLECTIONS.{i}"} for i in range(n)]}
    flags = lambda s: encode_entities(s, legal_actions(s))["cand_flag"].tolist()
    assert [flags(page(n)) for n in (1, 2, 4)] == [[0], [1 + KEEP_ALIVE.index("event")] * 2, [1 + KEEP_ALIVE.index("event")] * 4]


def test_a_committed_card_is_held_open_where_it_can_be_taken_until_the_deck_has_it():
    """KEEP_ALIVE "commit": taking (reward) or buying (shop) a committed card the deck does not hold yet, beside
    another choice. Nothing without a commitment, for another card, for a second copy, or outside rewards and shops."""
    from sts2_env.game.entities import KEEP_ALIVE
    mark = 1 + KEEP_ALIVE.index("commit")
    bare = lambda c: c["id"].split(".", 1)[-1]

    def flagged(s, commit):
        legal = legal_actions(s)
        e = encode_entities(s, legal, commit=commit)
        return [legal[int(a)] for a, f in zip(e["cand_action"], e["cand_flag"]) if f == mark]

    r = json.loads(json.dumps(STATES["card_reward"]))
    names = [bare(c) for c in r["cards"]]
    k = names.index("ANGER")
    assert [(c["action"], c["args"]["card_index"]) for c in flagged(r, ("ANGER", "RUPTURE"))] == [("select_card_reward", k)]
    assert not flagged(r, ()) and not flagged(r, ("RUPTURE",))
    every = encode_entities(r, legal_actions(r), commit=("ANGER",))["cand_flag"].tolist()  # "card": all others, the way out too
    assert sorted(every) == [mark] + [1 + KEEP_ALIVE.index("card")] * (len(every) - 1) and len(every) == len(names) + 1
    r["player"] = {**(r.get("player") or {}), "deck": [{"id": "CARD.ANGER"}]}
    assert not flagged(r, ("ANGER",))  # held already
    s = json.loads(json.dumps(STATES["shop"]))
    s["player"] = {**(s.get("player") or {}), "gold": 999}
    want = s["cards"][0]
    want["id"] = "CARD.BULLY"  # the engine sends it; this sample is from before
    got = flagged(s, (bare(want),))
    assert got and {c["action"] for c in got} == {"buy_card"} and want["index"] in {c["args"]["card_index"] for c in got}
    f = _fight()
    assert not flagged(f, tuple(bare(c) for c in f["hand"]))


def test_offsets_of_options_added_later_start_at_zero():
    """A checkpoint from before an option joined KEEP_ALIVE has a shorter alive_bias: its offsets stay, the new ones are 0."""
    m = EntityPolicy(d=32, layers=1, heads=2)
    old = m.state_dict()
    old["alive_bias"] = torch.tensor([0.0, 1.0, 2.0, 20.0])
    n = EntityPolicy(d=32, layers=1, heads=2)
    n.load_state_dict(old)
    assert n.alive_bias.tolist() == [0.0, 1.0, 2.0, 20.0] + [0.0] * (len(m.alive_bias) - 4)
    n.load_state_dict(n.state_dict())  # and one of today's size loads as it is
    assert n.alive_bias.tolist()[:4] == [0.0, 1.0, 2.0, 20.0]


def test_a_committed_card_has_a_floor_of_its_own():
    """--floor-commit moves the "commit" offset only, --floor the others only; an option nobody was offered stays."""
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, "scripts")
    from sts2_env.game.entities import KEEP_ALIVE
    from train_entity import hold_all_open
    c, e, r = (1 + KEEP_ALIVE.index(k) for k in ("commit", "elite", "remove"))
    a = SimpleNamespace(floor=0.05, floor_commit=0.5, floor_gain=0.5)
    bias, stats = torch.zeros(1 + len(KEEP_ALIVE)), {"p_elite": 0.2, "p_commit": 0.2}
    bias[r] = 3.0
    hold_all_open(bias, stats, a)
    assert bias[c] > 0.4 and bias[e] == 0 and bias[r] == 3.0  # 0.2 is above 0.05 and below 0.5
    assert stats["bias_commit"] == float(bias[c]) and stats["bias_remove"] == 3.0
    a.floor_commit, was = 0.0, float(bias[c])
    hold_all_open(bias, {"p_commit": 0.0}, a)
    assert float(bias[c]) == was  # off: the offset is left alone


def test_hold_open_brings_a_dropped_option_back_to_the_floor_and_gives_way():
    """--floor: the logit offset of a KEEP_ALIVE option climbs until the option is tried about the floor of
    the time, without overshoot and with no reward; it touches no other candidate and sinks to 0 again
    once the policy's own probability is above the floor. Without --floor it is 0: nothing changes."""
    import sys
    sys.path.insert(0, "scripts")
    from train_entity import hold_open
    torch.manual_seed(0)
    s = json.loads(json.dumps(STATES["shop"]))
    s["player"] = {**(s.get("player") or {}), "gold": 999}
    e = encode_entities(s, legal_actions(s))
    i, n = e["cand_flag"].tolist().index(3), len(e["cand_flag"])
    model = EntityPolicy(**SIZES["student"])
    assert not model.alive_bias.any()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    prob = lambda: float(torch.softmax(model(collate([e]))[0][0], -1)[i])
    while prob() > 1e-4:  # a policy that learned never to remove (long12: 7e-4 at the median)
        opt.zero_grad()
        torch.log_softmax(model(collate([e]))[0][0], -1)[i].backward()
        opt.step()
    with torch.no_grad():
        before = model(collate([e]))[0][0, :n].clone()
        assert 1e-9 < prob() <= 1e-4
        seen = []
        for _ in range(14):
            model.alive_bias[3] = hold_open(float(model.alive_bias[3]), prob(), floor=0.05)
            seen.append(prob())
        assert 0.04 < seen[-1] < 0.06 and max(seen) < 0.07
        shift = model(collate([e]))[0][0, :n] - before
        assert shift[i] > 3 and float(shift.abs().sum() - shift[i]) < 1e-4  # only the flagged candidate moved
    assert hold_open(4.0, 0.5, floor=0.05) < 4.0 and hold_open(0.0, 0.5, floor=0.05) == 0.0  # gives way, never below 0


def test_an_offset_moved_after_the_play_shows_as_the_played_choices_first_ratio():
    """--floor: the learner must read the offset the actor played with (train_entity.ppo moves it before the
    actor takes the weights). gap_<option> = the played option's log-ratio before the first step: 0 then,
    the shift when the offset moved in between (12-19: above the clip only negative advantages have a
    gradient, and the policy's own logit ran from the rising offset). The KL is also given per group."""
    import math
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, "scripts")
    from train_entity import _ppo_update
    torch.manual_seed(0)
    s = json.loads(json.dumps(STATES["shop"]))
    s["player"] = {**(s.get("player") or {}), "gold": 999}
    e = encode_entities(s, legal_actions(s))
    k = e["cand_flag"].tolist().index(3)
    model = EntityPolicy(**SIZES["student"])
    with torch.no_grad():
        lp = torch.log_softmax(model(collate([e]))[0][0], -1)[k]
    data = [{"obs": e, "k": k, "logp": float(lp), "adv": adv, "ret": 0.0} for adv in (1.0, -1.0, 1.0, -1.0)]
    a = SimpleNamespace(epochs=1, minibatch=4, clip=0.2, vf_coef=0.5, ent_coef=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0)  # no step moves the weights: only the offset differs
    assert abs(_ppo_update(model, opt, data, a, "cpu", None)["gap_remove"]) < 1e-4
    model.alive_bias[3] += 1.0
    r = _ppo_update(model, opt, data, a, "cpu", None)
    p = float(lp.exp())
    assert abs(r["gap_remove"] - (1.0 - math.log(1 - p + p * math.e))) < 1e-3
    assert r["kl_combat"] == 0 and abs(r["kl_ooc"] - r["approx_kl"]) < 1e-6 and r["kl_ooc"] > 0.05  # a shop: out of combat
    # --overlap: the first half was played before the offset moved. Each half read with the offset it was played with:
    # nothing has moved. The KL of the update is that of the half the newest weights played, the other half's stands apart.
    with torch.no_grad():
        now = float(torch.log_softmax(model(collate([e]))[0][0], -1)[k])
    held = {0: model.alive_bias.clone(), 1: model.alive_bias.clone()}
    held[0][3] -= 1.0
    mixed = [{**t, "ver": i // 2, "logp": float(lp) if i < 2 else now} for i, t in enumerate(data)]
    r = _ppo_update(model, opt, mixed, a, "cpu", None, held=held)
    assert max(abs(r[x]) for x in ("gap_remove", "approx_kl", "kl_lag")) < 1e-4 and r["stale"] == 0.5
    r = _ppo_update(model, opt, mixed, a, "cpu", None)  # read with today's offset: the older half starts apart
    assert abs(r["approx_kl"]) < 1e-4 and r["kl_lag"] > 0.05 and r["gap_remove"] > 0.1
    # 9 samples in minibatches of 4: two equal pieces, not 4 + 4 + a step on the one sample left over
    assert _ppo_update(model, opt, data * 2 + data[:1], a, "cpu", None)["steps_taken"] == 2


def test_keep_plays_an_option_often_enough_without_pushing_it_down():
    """--keep: worker and learner raise a KEEP_ALIVE option to the same probability; below it only a good outcome of its own moves
    the option against the others; and a shop decision as a bandit, removal worth 1 less than the rest: --floor's offset lets the
    network's own log-probability fall for good (its race, 12-23), --keep does not, and once removal pays the network takes it up."""
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, "scripts")
    from sts2_env.game.entity_model import raised
    from sts2_env.game.rollout_worker import choose
    from train_entity import _ppo_update, hold_open
    z = torch.tensor([[1.0, -6.0, 0.5, -7.0, -1e9], [0.0, 0.2, 0.1, -1e9, -1e9]], requires_grad=True)
    flag = torch.tensor([[0, 1, 0, 1, 0], [0, 3, 0, 0, 0]])
    acting, low = raised(z, flag, 0.05)
    lp = torch.log_softmax(acting, -1)
    assert low.tolist() == [[False, True, False, True, False], [False] * 5]
    assert torch.allclose(lp.exp()[0, [1, 3]], torch.tensor([0.05, 0.05])) and torch.equal(lp[1], torch.log_softmax(z, -1)[1])
    assert torch.allclose(lp[0, 0] - lp[0, 2], z[0, 0] - z[0, 2])  # the others share the rest as before
    for row, n in ((0, 4), (1, 3)):
        seen = dict(choose(z[row, :n].detach().numpy(), np.random.default_rng(i), 0.0, flag[row, :n].numpy(), 0.05) for i in range(400))
        assert len(seen) == n and all(abs(v - float(lp[row, k])) < 1e-5 for k, v in seen.items())
    # --keep-card: a least probability of its own, by flag, and none for the unflagged; worker and learner agree
    keep, flag = (0.0, 0.05, 0.05, 0.05, 0.05, 0.02), torch.tensor([[5, 1, 5, 5, 0], [0, 3, 5, 0, 0]])
    acting, low = raised(z, flag, keep)
    lp = torch.log_softmax(acting, -1)
    assert low.tolist() == [[False, True, False, True, False], [False] * 5] and torch.allclose(lp.exp()[0, [1, 3]], torch.tensor([0.05, 0.02]))
    seen = dict(choose(z[0, :4].detach().numpy(), np.random.default_rng(i), 0.0, flag[0, :4].numpy(), keep) for i in range(600))
    assert len(seen) == 4 and all(abs(v - float(lp[0, k])) < 1e-5 for k, v in seen.items())

    # --floor-commit 0.4 beside them: two promised cards nobody wants on one screen, and still a distribution
    keep, flag = (0.0, 0.05, 0.05, 0.05, 0.4, 0.02), torch.tensor([[4, 5, 4, 5, 0]])
    p = torch.softmax(raised(torch.tensor([[-9.0, 5.0, -8.0, -7.0, -1e9]]), flag, keep)[0], -1)
    assert torch.allclose(p, torch.tensor([[0.4, 0.18, 0.4, 0.02, 0.0]]), atol=1e-4)

    s = json.loads(json.dumps(STATES["shop"]))
    s["player"] = {**(s.get("player") or {}), "gold": 999}
    e = encode_entities(s, legal_actions(s))
    n, R = len(e["cand_flag"]), e["cand_flag"].tolist().index(3)

    def run(keep, rounds=45, worth=-1.0, model=None):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        model = model or EntityPolicy(**SIZES["student"])
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        a = SimpleNamespace(epochs=1, minibatch=96, clip=0.2, vf_coef=0.0, ent_coef=0.05, keep=keep)
        cand_flag = torch.from_numpy(np.asarray(e["cand_flag"], np.int64))[None]
        for _ in range(rounds):
            with torch.no_grad():
                lp = torch.log_softmax(raised(model(collate([e]))[0][:, :n].double(), cand_flag, keep)[0], -1)[0].numpy()
            p = np.exp(lp) / np.exp(lp).sum()
            data = [{"obs": e, "k": int(k), "logp": float(lp[k]), "adv": float(rng.normal() + worth * ((k == R) - p[R])), "ret": 0.0}
                    for k in rng.choice(n, 96, p=p)]
            _ppo_update(model, opt, data, a, "cpu", None)
            if not keep:
                model.alive_bias[3] = hold_open(float(model.alive_bias[3]), float(p[R]), floor=0.05)
        with torch.no_grad():
            model.alive_bias[3] = 0.0
            return float(torch.log_softmax(model(collate([e]))[0][0], -1)[R]), model
    (raced, _), (kept, model) = run(0.0), run(0.05)
    assert raced < -9 and kept > -5
    assert run(0.05, 40, 1.0, model)[0] > -0.7


def test_curriculum_follows_the_win_rate(tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    from train_entity import ASCENSIONS, Curriculum
    path, state = str(tmp_path / "ascension.json"), {}
    c = Curriculum(state, path, win=0.15, games=20)
    p = c.probs()
    assert (p[0], p[1], p[2], p[10]) == (0.4, 0.3, 0.2, 0.1) and abs(sum(p) - 1) < 1e-9
    ep = lambda a, won, start=0: {"ascension": a, "player_won": won, "start_floor": start}
    out = c.update([ep(1, i % 4 == 0) for i in range(20)] + [ep(2, False)] * 20 + [ep(5, True, start=17)] * 30)
    assert out["asc_frontier"] == 1 and out["asc_win_frontier"] == 0.25 and out["asc_win_next"] == 0.0
    saved = json.load(open(path, encoding="utf-8"))
    assert saved["frontier"] == 1 and saved["probs"][2] == 0.3  # boss restarts (start_floor) never count
    assert Curriculum(state, path, 0.15, 20).s["frontier"] == 1  # --resume: the state carries on
    for f in range(ASCENSIONS):
        q = Curriculum({"asc": {"frontier": f, "recent": {}}}, str(tmp_path / "x.json"), 0.15, 20).probs()
        assert abs(sum(q) - 1) < 1e-9 and min(q) >= 0 and q[ASCENSIONS - 1] >= 0.1


def test_boss_saves_carry_their_ascension():
    from sts2_env.game.env import save_ascension
    assert save_ascension("runs/x/boss_saves/31000001_A3_a2_f33.save", 10) == 3
    assert save_ascension("runs/x/boss_saves/31000001_a2_f33.save", 10) == 10  # taken before runs had their own


def _fight(**extra):
    """A fight with a deck of two Strikes and a Defend, one Strike in hand."""
    card = lambda cid, **kw: {"id": cid, "type": "Attack", "cost": 1, "upgraded": False, "stats": {"damage": 6}, **kw}
    s = json.loads(json.dumps(STATES["combat_multi"]))
    s["hand"] = [card("CARD.STRIKE_IRONCLAD", index=0, can_play=True, target_type="AnyEnemy")]
    s["player"]["deck"] = [card("CARD.STRIKE_IRONCLAD"), card("CARD.STRIKE_IRONCLAD"), card("CARD.DEFEND_IRONCLAD", type="Skill")]
    return {**s, **extra}


def test_piles_tell_where_each_copy_is():
    """Observation v4: in a fight a deck token counts its copies in the draw / discard / exhaust pile and in
    hand; a card only the piles hold gets a token too. Without pile lists (older engine) nothing is written."""
    from sts2_env.game.entities import PILE0, hid
    burn = {"id": "CARD.BURN", "type": "Status", "cost": -1, "upgraded": False}
    s = _fight(draw_pile=[{"id": "CARD.STRIKE_IRONCLAD", "upgraded": False}, burn],
               discard_pile=[{"id": "CARD.DEFEND_IRONCLAD", "upgraded": False}], exhaust_pile=[burn])
    x = encode_entities(s, legal_actions(s))
    row = lambda cid: x["tok_num3"][[i for i, (t, k) in enumerate(zip(x["tok_type"], x["tok_id"])) if t == T["deck"] and k == hid(cid)][0]]
    assert row("CARD.STRIKE_IRONCLAD")[PILE0:PILE0 + 5].tolist() == pytest.approx([0.2, 0, 0, 0.2, 1])   # one to draw, one in hand
    assert row("CARD.DEFEND_IRONCLAD")[PILE0:PILE0 + 5].tolist() == pytest.approx([0, 0.2, 0, 0, 1])
    assert row("CARD.BURN")[PILE0:PILE0 + 5].tolist() == pytest.approx([0.2, 0, 0.2, 0, 1])               # not in the deck at all
    shuffled = {**s, "draw_pile": s["draw_pile"][::-1]}
    y = encode_entities(shuffled, legal_actions(shuffled))
    assert sorted(map(bytes, x["tok_num3"])) == sorted(map(bytes, y["tok_num3"]))  # the order of a pile carries nothing
    old = _fight()
    z = encode_entities(old, legal_actions(old))
    assert not z["tok_num3"][:, PILE0:].any() and len(z["tok_type"]) == len(x["tok_type"]) - 1


def test_kept_deck_pile_and_relic_tokens_are_those_made_anew():
    """entities._keep: a state encoded after another one, or after the same one, reads as if it came first."""
    from sts2_env.game import entities
    a = _fight()
    p = a["player"]
    b = _fight(player={**p, "deck": p["deck"][1:], "relics": [{"id": "RELIC.VAJRA", "vars": {"Strength": 2}}]}, discard_pile=p["deck"][:2])
    encode = lambda s, commit: encode_entities(s, legal_actions(s), commit=commit)
    for s, commit in [(a, ()), (b, ()), (a, ("BASH",)), (a, ("BASH",)), (b, ("RUPTURE",)), (a, ())]:
        kept = encode(s, commit)
        entities._kept.__dict__.clear()
        new = encode(s, commit)
        assert all(np.array_equal(kept[k], new[k]) for k in new), commit


def test_packed_observation_is_the_dense_one():
    """encode_entities(packed=True), what the workers play with: every number of the wide arrays once, the rest as it is."""
    from sts2_env.game.entities import NUMS
    a = _fight()
    for s in (a, _fight(discard_pile=a["player"]["deck"][:2] + [{"id": "CARD.WOUND", "type": "Status"}]), *STATES.values()):
        s = json.loads(json.dumps(s))
        dense, packed = (encode_entities(s, legal_actions(s), commit=("RUPTURE",), packed=p) for p in (False, True))
        for k in dense:
            if k in NUMS:
                at, val = packed[k]
                assert len(set(at.tolist())) == len(at) == np.count_nonzero(dense[k]) and np.array_equal(dense[k].ravel()[at], val), k
            else:
                assert np.array_equal(dense[k], packed[k]), k


def test_second_id_separates_cards_that_share_a_row():
    from sts2_env.game.entities import hid, hid2
    assert hid("CARD.DEFEND_IRONCLAD") == hid("CARD.SHOCKWAVE") and hid2("CARD.DEFEND_IRONCLAD") != hid2("CARD.SHOCKWAVE")


def test_stats_carry_what_the_engine_says_about_a_card():
    from sts2_env.game.entities import STAT_SLOTS, _symlog, stat_rows
    s = _fight()
    s["hand"][0].update(stats={"damage": 8, "vulnerablepower": 2, "cards": 0}, keywords=["Exhaust"], rarity="Uncommon")
    x = encode_entities(s, legal_actions(s))
    i = [j for j, t in enumerate(x["tok_type"]) if t == T["hand"]][0]
    got = {(int(a), int(b)): float(v) for a, b, v in zip(x["tok_stat"][i][0::2], x["tok_stat"][i][1::2], x["tok_stat_val"][i][0::2]) if a}
    want = {stat_rows("kw:Exhaust"): 1.0, stat_rows("rarity:Uncommon"): 1.0, stat_rows("stat:damage"): _symlog(8),
            stat_rows("stat:vulnerablepower"): _symlog(2)}  # a variable at 0 is left out
    assert got == pytest.approx(want) and x["stat_cut"] == 0
    s["hand"][0]["stats"] = {f"v{k}": 1 for k in range(STAT_SLOTS + 3)}
    assert encode_entities(s, legal_actions(s))["stat_cut"] == 5  # 2 + 11 pairs, 8 fit: the rest is counted, never silent


def test_old_checkpoint_scores_unchanged_with_v4_inputs():
    """A checkpoint from before observation v4 (16 v3 columns, no second ids, no stat table) scores a state
    with piles, stats and second ids exactly as it scores the same state without them."""
    from sts2_env.game.entities import PILE0
    m = EntityPolicy()
    old = {k: (v[:, :16] if k == "num3.weight" else v) for k, v in m.state_dict().items()
           if not k.startswith(("id_emb2.", "stat_emb."))}
    torch.nn.init.normal_(m.num3.weight)  # an old checkpoint's v3 layer was trained
    old["num3.weight"] = m.num3.weight[:, :16].detach().clone()
    m2 = EntityPolicy()
    missing, unexpected = m2.load_state_dict(old, strict=False)
    assert not unexpected and all(k.startswith(("id_emb2.", "stat_emb.")) for k in missing)
    s = _fight(draw_pile=[{"id": "CARD.STRIKE_IRONCLAD", "upgraded": False}], discard_pile=[], exhaust_pile=[])
    s["hand"][0].update(keywords=["Exhaust"], rarity="Common")
    x = encode_entities(s, legal_actions(s))
    bare = {k: v for k, v in x.items() if k not in ("tok_id2", "tok_stat", "tok_stat_val")}
    bare["tok_num3"] = x["tok_num3"][:, :16].copy()  # as a sample stored before v4
    assert x["tok_stat"].any() and x["tok_num3"][:, PILE0:].any()
    with torch.no_grad():
        assert torch.equal(m2(collate([x]))[0], m2(collate([bare]))[0])


def test_hl_critic_starts_at_the_scalar_critics_values():
    """--hl-bins from a scalar checkpoint: the same logits, and the mean over the bins is the old value."""
    xs = [encode_entities(s, legal_actions(s)) for s in STATES.values() if legal_actions(s)]
    b = collate(xs)
    torch.manual_seed(0)
    old = EntityPolicy(d=32, layers=1, heads=2)
    with torch.no_grad():  # values a few units apart, like real returns
        for head, bias in ((old.value, 2.0), (old.value_ooc, 3.0)):
            head[2].weight.mul_(4)
            head[2].bias.fill_(bias)
    new = EntityPolicy(d=32, layers=1, heads=2, hl_bins=160)
    new.load_state_dict(old.state_dict())
    with torch.no_grad():
        (lo, vo), (ln, vn, dist) = old(b), new(b, dist=True)
    assert torch.equal(lo, ln) and dist.shape == (len(xs), 160)
    inside = (vo > -0.5) & (vo < 8.5)  # 3.5 widths of the starting curve from the range's ends
    assert inside.float().mean() > 0.8 and vo[inside].std() > 0.3
    assert torch.allclose(vo[inside], vn[inside], atol=2e-3)


def test_hl_target_is_a_normal_curve_folded_into_the_bins():
    from sts2_env.game.entity_model import hl_loss, hl_target
    edges = torch.linspace(-4, 12, 161)
    centers = (edges[:-1] + edges[1:]) / 2
    t = hl_target(torch.tensor([-10.0, 0.33, 5.0, 30.0]), edges, 0.075)
    assert torch.allclose(t.sum(-1), torch.ones(4))
    assert t[0, 0] > 0.999 and t[3, -1] > 0.999  # beyond the range: the end bin
    assert abs(float(t[1] @ centers) - 0.33) < 1e-3 and abs(float(t[2] @ centers) - 5.0) < 1e-3
    ret = torch.tensor([0.33])
    assert hl_loss(torch.log(t[1:2] + 1e-9), ret, edges) < hl_loss(torch.zeros(1, 160), ret, edges)


def test_fork_with_hl_heads_keeps_adam_for_every_other_parameter(tmp_path):
    """scripts/fork_run.py --hl-bins: HL heads that start at the old values; Adam's moments stay for every
    parameter whose shape did not change, and the optimizer of the HL model loads them."""
    import os
    import subprocess
    import sys
    root = Path(__file__).parent.parent
    m = EntityPolicy(d=32, layers=1, heads=2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    xs = [encode_entities(s, legal_actions(s)) for s in STATES.values() if legal_actions(s)]
    logits, value = m(collate(xs))
    (logits[collate(xs)["cand_mask"]].mean() + value.mean()).backward()
    opt.step()
    src = tmp_path / "src"
    (src / "boss_saves").mkdir(parents=True)
    torch.save({"config": m.config, "state": m.state_dict(), "opt": opt.state_dict(), "meta": {"steps": 5}},
               src / "last.pt")
    out = tmp_path / "fork"
    subprocess.run([sys.executable, str(root / "scripts" / "fork_run.py"), str(src), str(out), "--hl-bins", "16"],
                   check=True, env={**os.environ, "PYTHONPATH": str(root)})
    ck = torch.load(out / "last.pt", weights_only=False)
    assert ck["config"]["hl_bins"] == 16 and ck["meta"]["steps"] == 0
    hl = EntityPolicy(**ck["config"])
    hl.load_state_dict(ck["state"])
    names = [n for n, _ in hl.named_parameters()]
    changed = {i for i, n in enumerate(names) if n.startswith(("value.2.", "value_ooc.2."))}
    had = set(opt.state_dict()["state"])  # Adam keeps moments only for parameters that had a gradient
    assert len(changed) == 4 and set(ck["opt"]["state"]) == had - changed and had & changed
    opt2 = torch.optim.AdamW(hl.parameters(), lr=1e-3, weight_decay=0.0)
    opt2.load_state_dict(ck["opt"])
    with torch.no_grad():
        assert torch.allclose(hl(collate(xs))[1], m(collate(xs))[1], atol=0.05)


def _fights_with_draw_order():
    """Fight states as the sts2-cli-priv engine sends them with STS2_PRIVILEGED=1 (hand cards as the draw order)."""
    fights = [s for s in STATES.values() if s.get("decision") == "combat_play" and legal_actions(s)]
    return fights, [{**s, "draw_order": (s.get("hand") or [])[::-1]} for s in fights]


def test_priv_critic_reads_the_draw_order_and_the_policy_never_does():
    """--priv-critic: the p_ tokens move the value of fights only; the logits are the same bit for bit with or
    without them, plain=True gives the value without them, and a fresh privileged model starts at the plain values."""
    fights, priv = _fights_with_draw_order()
    xs = [encode_entities(s, legal_actions(s)) for s in priv]
    plain = [encode_entities(s, legal_actions(s)) for s in fights]
    ooc = [encode_entities(s, legal_actions(s)) for s in STATES.values()
           if s.get("decision") != "combat_play" and legal_actions(s)][:3]
    assert all("p_tok_id" in x for x in xs) and not any("p_tok_id" in x for x in plain + ooc)
    torch.manual_seed(0)
    m = EntityPolicy(d=32, layers=1, heads=2, priv=True)
    b, b0, n = collate(xs + ooc), collate(plain + ooc), len(xs)
    with torch.no_grad():
        (l, v), (l0, v0) = m(b), m(b0)
        assert torch.equal(l, l0) and torch.equal(v, v0)  # the residual starts at zero
        m.priv_out[2].weight.normal_()
        (l, v, vp, _), (l0, v0) = m(b, plain=True), m(b0)
    assert torch.equal(l, l0) and torch.equal(vp, v0)
    assert (v[:n] != v0[:n]).all() and torch.equal(v[n:], v0[n:])


def test_critic_pull_weakens_only_the_critics_pull_on_the_shared_body():
    """--critic-pull: the outputs and the critic's own gradients stay the same; the body gets that share of the critic's gradient and
    all of the policy's."""
    fights, priv = _fights_with_draw_order()
    b = collate([encode_entities(s, legal_actions(s)) for s in priv])
    torch.manual_seed(0)
    m = EntityPolicy(d=32, layers=1, heads=2, priv=True)
    m.priv_out[2].weight.data.normal_()
    grads, outs = {}, {}
    for pull in (1.0, 0.25, 0.0):
        m.critic_pull = pull
        for part in ("critic", "policy"):
            m.zero_grad()
            l, v, boss, plain, _ = m(b, aux=True, plain=True)
            (v.sum() + boss.sum() + plain.sum() if part == "critic" else torch.log_softmax(l, -1)[:, 0].sum()).backward()
            grads[pull, part] = {n: q.grad.clone() if q.grad is not None else torch.zeros_like(q) for n, q in m.named_parameters()}
            outs[pull] = torch.cat([l.flatten(), v, boss, plain]).detach()
    own = ("value.", "value_ooc.", "boss_head.", "priv_")
    for pull in (0.25, 0.0):
        assert torch.equal(outs[1.0], outs[pull])
        for n, g in grads[1.0, "critic"].items():
            assert torch.allclose(grads[pull, "critic"][n], g * (1 if n.startswith(own) else pull), atol=1e-4), n
            assert torch.equal(grads[pull, "policy"][n], grads[1.0, "policy"][n]), n
    assert grads[1.0, "critic"]["enc.layers.0.linear1.weight"].abs().sum() > 0


def test_priv_values_replace_the_fight_values_before_the_advantages():
    import contextlib
    import sys
    sys.path.insert(0, "scripts")
    from train_entity import _priv_values, flat
    fights, priv = _fights_with_draw_order()
    torch.manual_seed(0)
    m = EntityPolicy(d=32, layers=1, heads=2, priv=True)
    with torch.no_grad():
        m.priv_out[2].weight.normal_()
    steps = [{"obs": encode_entities(s, legal_actions(s)), "value": 7.0} for s in priv + fights]
    res = _priv_values(m, {0: steps[:3], 1: steps[3:]}, flat([t["obs"] for t in steps], "cpu"), contextlib.nullcontext(), n=2)
    with torch.no_grad():
        want = m(collate([t["obs"] for t in steps[:len(priv)]]))[1]
    assert res["priv_steps"] == len(priv) and res["priv_dv"] > 0
    assert torch.allclose(torch.tensor([t["value"] for t in steps[:len(priv)]]), want, atol=1e-5)
    assert all(t["value"] == 7.0 for t in steps[len(priv):])  # no draw order: the actor's value stays


def test_fork_with_priv_critic_keeps_adam_for_every_old_parameter(tmp_path):
    """scripts/fork_run.py --priv: the privileged layers come last with no Adam state; every other parameter keeps
    its moments, the optimizer of the new model loads them, and the fork plays and values as its parent."""
    import os
    import subprocess
    import sys
    root = Path(__file__).parent.parent
    m = EntityPolicy(d=32, layers=1, heads=2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    _, priv = _fights_with_draw_order()
    xs = [encode_entities(s, legal_actions(s)) for s in priv]
    logits, value = m(collate(xs))
    (logits[collate(xs)["cand_mask"]].mean() + value.mean()).backward()
    opt.step()
    src = tmp_path / "src"
    (src / "boss_saves").mkdir(parents=True)
    torch.save({"config": m.config, "state": m.state_dict(), "opt": opt.state_dict(), "meta": {"steps": 5}},
               src / "last.pt")
    out = tmp_path / "fork"
    subprocess.run([sys.executable, str(root / "scripts" / "fork_run.py"), str(src), str(out), "--priv"],
                   check=True, env={**os.environ, "PYTHONPATH": str(root)})
    ck = torch.load(out / "last.pt", weights_only=False)
    assert ck["config"]["priv"] and ck["meta"]["steps"] == 0
    p = EntityPolicy(**ck["config"])
    p.load_state_dict(ck["state"])
    names = [n for n, _ in p.named_parameters()]
    new = {i for i, n in enumerate(names) if n.startswith("priv_")}
    assert new == set(range(len(names) - len(new), len(names))) and len(new) == 9
    assert set(ck["opt"]["state"]) == set(opt.state_dict()["state"]) and not new & set(ck["opt"]["state"])
    opt2 = torch.optim.AdamW(p.parameters(), lr=1e-3, weight_decay=0.0)
    opt2.load_state_dict(ck["opt"])
    with torch.no_grad():
        (l1, v1), (l2, v2) = m(collate(xs)), p(collate(xs))
    assert torch.equal(l1, l2) and torch.equal(v1, v2)


def test_commitment_flags_its_cards_and_names_the_one_not_held_yet():
    """A run's commitment (env reset option "commit"): every hand, deck and offered token of a committed card has
    the COMMIT slot at 1, and a committed card the deck lacks gets a deck token of its own (count 0). Without a
    commitment the arrays are exactly what they were."""
    import numpy as np

    from sts2_env.game.entities import COMMIT, hid
    s = _fight()
    x = encode_entities(s, legal_actions(s))
    y = encode_entities(s, legal_actions(s), commit=("STRIKE_IRONCLAD", "RUPTURE"))
    at = lambda e, cid: {i for i, k in enumerate(e["tok_id"]) if k == hid(cid)}
    assert {i for i in range(len(y["tok_type"])) if y["tok_num3"][i, COMMIT]} == at(y, "CARD.STRIKE_IRONCLAD") | at(y, "CARD.RUPTURE")
    assert len(at(y, "CARD.STRIKE_IRONCLAD")) == 2  # the one in hand and the deck's
    (r,) = at(y, "CARD.RUPTURE")
    assert y["tok_type"][r] == T["deck"] and not y["tok_num"][r].any() and len(y["tok_type"]) == len(x["tok_type"]) + 1
    z = encode_entities(s, legal_actions(s), commit=())
    assert all(np.array_equal(x[k], z[k]) for k in x)
    offer = STATES["card_reward"]  # VICIOUS, IRON_WAVE, ANGER
    o = encode_entities(offer, legal_actions(offer), commit=("ANGER",))
    flagged = [int(o["tok_type"][i]) for i in range(len(o["tok_type"])) if o["tok_num3"][i, COMMIT]]
    assert flagged == [T["deck"], T["offer"]]  # not held yet (its own deck token), and offered
    for d, n in (("card_reward", 0), ("shop", 0), ("card_select", 1)):  # one copy keeps the promise: a further one on offer is a card like any other; one to remove or upgrade is still the promised one
        s = {"decision": d, "player": {"deck": [{"id": "CARD.ANGER"}]}, "cards": [{"id": "CARD.ANGER", "index": 0, "cost": 50}, {"id": "CARD.BASH", "index": 1, "cost": 50}]}
        o = encode_entities(s, legal_actions(s), commit=("ANGER",))
        assert [int(t) for t, c in zip(o["tok_type"], o["tok_num3"][:, COMMIT]) if c] == [T["deck"]] + [T["offer"]] * n


def test_commitment_flag_changes_nothing_until_its_weights_are_learned():
    """Slot COMMIT was never used: its weights are 0 in every checkpoint, so a model scores a state whose
    committed cards it holds exactly as before; it learns from there."""
    from sts2_env.game.entities import COMMIT
    torch.manual_seed(0)
    m = EntityPolicy(d=32, layers=1, heads=2)
    torch.nn.init.normal_(m.num3.weight)  # a trained v3 layer ...
    with torch.no_grad():
        m.num3.weight[:, COMMIT] = 0  # ... whose COMMIT column never saw a 1
    s = _fight()
    x, y = (encode_entities(s, legal_actions(s), commit=c) for c in ((), ("STRIKE_IRONCLAD",)))
    assert y["tok_num3"][:, COMMIT].any()
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(m(collate([x])), m(collate([y]))))


def test_a_promise_is_paid_behind_the_fight(tmp_path):
    """SHAPING_COMMIT_BONUS: half for each committed card the deck holds, half for each one the fight saw played (once), with
    the first step outside the fight; nothing in a fight, for other cards, for a failed play or with shaping off."""
    from collections import Counter

    from sts2_env.game.env import STS2GameEnv
    dll = tmp_path / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()  # no engine is started: only the constructor runs
    env = STS2GameEnv(cli_dir=tmp_path, reward_shaping=True, rewards={"SHAPING_COMMIT_BONUS": 0.12})
    env.commit, env._commit_paid, env._commit_n, env._commit_due, env._engine_error = ("RUPTURE", "ANGER"), set(), Counter(), 0.0, None
    env._state = {"hand": [{"id": "CARD.RUPTURE", "index": 0}, {"id": "CARD.ANGER", "index": 1}, {"id": "CARD.BASH", "index": 2}]}
    play = lambda k: env._committed_play({"action": "play_card", "args": {"card_index": k}})
    assert (play(0), play(1), play(2)) == ("RUPTURE", "ANGER", None)
    assert env._committed_play({"action": "end_turn"}) is None

    def fight(held, plays, error=None):
        """The rewards of the steps: into the fight, each play, the last blow, the first step outside, the next."""
        env._held, env._in_combat, out = held, True, []
        out.append(env._commit_pay(None, False))
        for c in plays:
            env._engine_error = error
            out.append(env._commit_pay(c, True))
        env._engine_error, env._in_combat = None, False
        return [*out, env._commit_pay(None, True), env._commit_pay(None, False), env._commit_pay(None, False)]
    assert fight(("RUPTURE",), ["RUPTURE", "RUPTURE"]) == pytest.approx([0, 0, 0, 0, 0.12, 0])  # held and played: the whole bonus, once
    assert fight(("RUPTURE",), []) == pytest.approx([0, 0, 0.06, 0])  # held only
    assert fight((), []) == pytest.approx([0, 0, 0, 0])
    assert fight((), ["ANGER"]) == pytest.approx([0, 0, 0, 0, 0])  # a copy made in the fight is not the deck's
    assert fight(("RUPTURE", "ANGER"), ["ANGER"]) == pytest.approx([0, 0, 0, 0.18, 0])
    assert fight(("ANGER",), ["ANGER"], error="x") == pytest.approx([0, 0, 0, 0.06, 0])
    assert env._commit_n == Counter(fights=6, paid=3)
    env.reward_shaping = False
    assert fight(("ANGER",), ["ANGER"]) == pytest.approx([0] * 5)


def test_a_promise_is_shown_at_offers_and_once_held_but_not_in_fights(tmp_path):
    from sts2_env.game.env import STS2GameEnv
    dll = tmp_path / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()  # no engine is started: only the constructor runs
    env = STS2GameEnv(cli_dir=tmp_path)
    env.commit, env._held = ("RUPTURE", "ANGER"), ()
    cards = lambda *names: [{"id": "CARD." + n} for n in names]

    def shown(*deck, fight=False, **s):
        env._in_combat = fight
        env._show_promise({"player": {"deck": cards(*deck)}, **s})
        return env._shown, env._held
    assert shown("BASH") == ((), ()) and shown("BASH", cards=cards("RUPTURE", "BASH")) == (("RUPTURE",), ())
    assert shown("BASH", bundles=[{"cards": cards("ANGER")}, {"cards": cards("BASH")}]) == (("ANGER",), ())
    assert shown("BASH", "RUPTURE") == (("RUPTURE",), ("RUPTURE",))
    assert shown(fight=True, cards=cards("ANGER")) == ((), ("RUPTURE",))  # what the deck holds is still known, for the payment
    assert shown("BASH", cards=cards("ANGER")) == (("ANGER",), ())  # given away

    # Corruption is in no reward and no shop: an ancient's relic brings it, so the promise shows at that option
    import sys
    sys.path.insert(0, "scripts")
    from eval_promise import takes
    from sts2_env.game.entities import COMMIT, KEEP_ALIVE
    env.commit = ("CORRUPTION",)
    room = {"decision": "event_choice", "event_name": "Darv", "player": {"hp": 50, "max_hp": 80, "deck": cards("BASH")},
            "options": [{"index": i, "text_key": "DARV.pages.INITIAL.options." + r} for i, r in enumerate(("ECTOPLASM", "DUSTY_TOME", "SOZU"))]}
    assert shown("BASH", **{k: v for k, v in room.items() if k != "player"}) == (("CORRUPTION",), ())
    legal = legal_actions(room)
    e = encode_entities(room, legal, commit=("CORRUPTION",))
    marked = [i for i in range(len(e["cand_src"])) if e["tok_num3"][e["cand_src"][i], COMMIT]]
    assert marked == takes(room, [legal[int(a)] for a in e["cand_action"]], "CORRUPTION") and len(marked) == 1
    assert e["cand_flag"][marked[0]] == 1 + KEEP_ALIVE.index("commit")


def test_what_goes_with_the_promised_card_is_marked_on_offers(tmp_path):
    """env._partners -> the "partner" pair of an offered card or shop relic, its first; without a promise nothing changes."""
    from sts2_env.game.entities import hid, stat_rows
    from sts2_env.game.env import PARTNERS, STS2GameEnv
    offer = STATES["card_reward"]  # VICIOUS, IRON_WAVE, ANGER
    x, y = (encode_entities(offer, legal_actions(offer), partners=p) for p in ({}, {"IRON_WAVE": 0.6}))
    rows = lambda e: [i for i in range(len(e["tok_type"])) if tuple(e["tok_stat"][i, :2]) == stat_rows("partner")]
    (i,) = rows(y)
    assert not rows(x) and y["tok_id"][i] == hid("CARD.IRON_WAVE") and y["tok_type"][i] == T["offer"] and tuple(y["tok_stat_val"][i, :2]) == pytest.approx((0.6, 0.6))
    assert all(np.array_equal(x[k], y[k]) for k in x if not k.startswith("tok_stat")) and x["stat_cut"] == y["stat_cut"]
    shop = {"decision": "shop", "player": {}, "relics": [{"id": "RELIC.VAJRA", "index": 0, "cost": 150}, {"id": "RELIC.ANCHOR", "index": 1, "cost": 150}]}
    (i,) = rows(encode_entities(shop, legal_actions(shop), partners={"R:VAJRA": 0.5}))
    import sys
    sys.path.insert(0, "scripts")
    from teach_partners import pushed  # what the lesson raises: of a bundle the best card, not only the one its option points at
    packs = {"decision": "bundle_select", "player": {}, "bundles": [{"index": k, "cards": [{"id": "CARD." + c} for c in b]} for k, b in enumerate((("INFERNO", "BASH"), ("ANGER", "CLASH")))]}
    assert [pushed(encode_entities(s, legal_actions(s), partners=p)).max() for s, p in ((packs, {"INFERNO": 0.5}), (packs, {}), (offer, {"IRON_WAVE": 0.6}))] == pytest.approx([0.5, 0, 0.6])
    assert sorted(pushed(encode_entities(packs, legal_actions(packs), partners={"INFERNO": 0.5})).tolist())[-2:] == [0.0, 0.5]

    dll = tmp_path / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()  # no engine is started: only the constructor runs
    env, cards = STS2GameEnv(cli_dir=tmp_path), lambda *names: [{"id": "CARD." + n} for n in names]
    env.commit, env._held, env._floor_offset = ("RUPTURE",), (), 0
    full = PARTNERS["RUPTURE"]["CRIMSON_MANTLE"]

    def marks(*deck, floor=0, fight=False, **s):
        env._in_combat, env._act_floor, env._state = fight, floor, {"context": {"floor": floor}}
        env._show_promise({"player": {"deck": cards(*deck)}, **s})
        return env._partners
    offered = dict(decision="card_reward", cards=cards("CRIMSON_MANTLE", "BASH"))
    assert marks("RUPTURE", **offered) == {"CRIMSON_MANTLE": full}
    assert marks("RUPTURE", "CRIMSON_MANTLE", **offered) == {"CRIMSON_MANTLE": round(full / 2, 2)} and not marks("RUPTURE", "CRIMSON_MANTLE", "CRIMSON_MANTLE", **offered)  # the second copy half, a third nothing
    assert 0 < marks("BASH", **offered)["CRIMSON_MANTLE"] < full  # the card is promised, not held: it may still come
    assert not marks("RUPTURE", fight=True, **offered) and not marks("RUPTURE", **{**offered, "decision": "card_select", "select_purpose": "upgrade"})
    assert set(marks("RUPTURE", decision="shop", cards=[], relics=[{"id": "RELIC." + r[2:]} for r in PARTNERS["RUPTURE"] if r[:2] == "R:"])) == {r for r in PARTNERS["RUPTURE"] if r[:2] == "R:"}
    env.commit = ()
    assert all(len(v) <= 10 and all(0 < s <= 1 for s in v.values()) for v in PARTNERS.values())


def test_a_promise_stays_out_of_the_credit_of_fights():
    """_promise_free_ends and _gae: the last moves before a reward that offers the promised card get no credit for the offer."""
    import copy
    import sys
    from contextlib import nullcontext
    sys.path.insert(0, "scripts")
    from train_entity import _gae, _promise_free_ends, flat
    from sts2_env.game.entities import COMMIT
    from sts2_env.game.rollout_worker import is_combat
    torch.manual_seed(0)
    model = EntityPolicy(**SIZES["student"])
    for w in (model.num3.weight, model.stat_emb.weight):
        torch.nn.init.normal_(w, std=1.0)  # a network that reacts to the marks
    fight = next(e for e in (encode_entities(s, legal_actions(s)) for s in STATES.values()) if is_combat(e))
    state = next(s for s in STATES.values() if not is_combat(encode_entities(s, legal_actions(s))))
    plain, marked = (encode_entities(state, legal_actions(state), commit=c) for c in ((), ("RUPTURE",)))
    assert marked["tok_num3"][:, COMMIT].sum() == 1 and len(marked["tok_type"]) == len(plain["tok_type"]) + 1  # the card the deck does not hold

    def run(behind):
        obs = [fight, fight, behind, fight]
        with torch.no_grad():
            v = model(collate(obs))[1].tolist()
        tr = {0: [{"obs": o, "combat": o is fight, "reward": 0.1, "done": False, "value": x} for o, x in zip(obs, v)]}
        n = _promise_free_ends(model, tr, flat(obs, torch.device("cpu")), nullcontext())
        return n, v, _gae(copy.deepcopy(tr), {0: 0.0}, 1.0, 0.95, cut=True)
    offer = STATES["card_reward"]  # and the mark of what goes with the promised card
    goes = [encode_entities(offer, legal_actions(offer), partners=p) for p in ({}, {"IRON_WAVE": 0.6})]
    for x, y in ((plain, marked), goes):
        (n0, v0, a), (n1, v1, b) = run(x), run(y)
        assert (n0, n1) == (0, 1) and abs(v0[2] - v1[2]) > 1e-3
        assert [t["adv"] for t in a[:2]] == pytest.approx([t["adv"] for t in b[:2]], abs=1e-4)  # the fight does not see it
        assert a[2]["adv"] != pytest.approx(b[2]["adv"], abs=1e-3)  # the decision behind it does


def test_adam_and_muon_are_one_optimizer_to_the_trainer(tmp_path):
    import copy
    import sys
    sys.path.insert(0, "scripts")
    from train_entity import AdamMuon
    torch.manual_seed(0)
    model = EntityPolicy(**SIZES["student"])
    opt = AdamMuon(model, 3e-4, 6e-4)
    assert [g["lr"] for g in opt.param_groups] == [3e-4, 6e-4]
    held = [id(q) for g in opt.param_groups for q in g["params"]]
    assert sorted(held) == sorted(id(q) for q in model.parameters())  # each parameter once
    batch = collate([encode_entities(s, legal_actions(s)) for s in STATES.values()])

    def step(m, o):
        logits, value = m(batch)
        o.zero_grad()
        (value.sum() + logits[batch["cand_mask"]].square().mean()).backward()
        o.step()
    before = copy.deepcopy(model.state_dict())
    step(model, opt)
    moved = {n: (q - before[n]).square().mean().sqrt().item() for n, q in model.named_parameters()}
    assert 0.3 < moved["enc.layers.0.linear1.weight"] / (0.2 * 6e-4) < 1.2  # Muon: 0.2 of its rate (less: a few samples, low rank)
    assert moved["value.0.weight"] > 0 and moved["num.weight"] > 0
    torch.save({"state": model.state_dict(), "opt": opt.state_dict()}, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt", weights_only=False)
    twin = EntityPolicy(**SIZES["student"])
    twin.load_state_dict(ck["state"])
    opt2 = AdamMuon(twin, 3e-4, 6e-4)
    opt2.load_state_dict(ck["opt"])
    step(model, opt)
    step(twin, opt2)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), twin.parameters()))


def test_the_trials_entrant_number_is_not_shown():
    """Unseeded dice for a greeting: as a number of the option it was 30 times larger than anything else there (12-24)."""
    s = lambda n: {"decision": "event_choice", "event_name": "Trial", "player": {"hp": 50, "max_hp": 80}, "options": [
        {"index": i, "text_key": f"TRIAL.{i}", "title": f"option {i}", "vars": {"EntrantNumber": n}} for i in range(2)]}
    x, y = (encode_entities(s(n), legal_actions(s(n))) for n in (0, 818))
    assert all(np.array_equal(x[k], y[k]) for k in x) and len(x["cand_kind"]) == 2


def test_files_a_dead_pc_left_full_of_zeros_are_dropped_and_saves_are_whole(tmp_path):
    from scripts.train_entity import drop_zeroed, save
    (tmp_path / "a.save").write_bytes(b"\0" * 5000)
    (tmp_path / "b.obs").write_bytes(b"")
    (tmp_path / "c.save").write_bytes(b'{"ok": 1}')
    assert drop_zeroed(str(tmp_path)) == 2 and [f.name for f in tmp_path.iterdir()] == ["c.save"]
    net = torch.nn.Linear(2, 2)
    net.config = {}
    save(net, str(tmp_path / "x.pt"), steps=7)
    assert torch.load(tmp_path / "x.pt", weights_only=False)["meta"]["steps"] == 7 and not (tmp_path / "x.pt.tmp").exists()
