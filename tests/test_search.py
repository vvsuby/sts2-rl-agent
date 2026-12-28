"""Combat search: a copy of the fight plays on to the next turn's first move; when another move than the policy's is played."""
import types

import numpy as np
import pytest

from sts2_env.game.search import Search


@pytest.fixture(autouse=True)
def no_engine(monkeypatch):
    monkeypatch.setattr("sts2_env.game.search.GameClient", lambda *a, **k: None)


class Shell:
    """The env around a copied fight: each step goes to the next of these states."""
    states = [{"decision": "combat_play", "round": 1}, {"decision": "card_select"}, {"decision": "combat_play", "round": 1},
              {"decision": "card_select"}, {"decision": "combat_play", "round": 2}, {"decision": "combat_play", "round": 2}]
    _in_combat, _engine_error, at = True, None, 0

    @property
    def _state(self):
        return self.states[self.at]

    def step(self, action):
        self.at += 1
        return None, 1.0, False, False, {}

    def entities(self):
        return {"cand_action": [0, 1]}


class Real(types.SimpleNamespace):
    """The real env at a decision."""
    _client = types.SimpleNamespace(request=lambda c: {"type": "room_save", "json": ""})

    def _legal(self):
        return self.legal


def test_a_copy_plays_through_card_choices():
    s, shell = Search(lambda env, e: (np.array([1.0, 0.0]), 5.0)), Shell()
    assert s._rollout(shell, 0) == 4 * 1.0 + 5.0
    assert shell.at == 4  # through both choices (they carry no round), to the first move of round 2
    shell.at = 1  # from a choice in the fight: the same
    assert s._rollout(shell, 0) == 3 * 1.0 + 5.0 and shell.at == 4
    s, shell = Search(lambda env, e: (np.array([1.0, 0.0]), 5.0), turns=2), Shell()
    shell.states = Shell.states + [{"decision": "combat_play", "round": 3}]
    assert s._rollout(shell, 0) == 6 * 1.0 + 5.0 and shell.at == 6  # --turns 2: to the first move of round 3


def test_outside_a_fight_a_copy_plays_on_to_the_map():
    s, shell = Search(lambda env, e: (np.array([1.0, 0.0]), 5.0)), Shell()
    shell._in_combat, shell.states = False, [{"decision": d} for d in ("card_reward", "rest_site", "map_select", "shop", "shop", "map_select")]
    assert s._rollout(shell, 0) == 2 * 1.0 + 5.0 and shell.at == 2


def test_another_move_is_played_only_if_clearly_better():
    env = Real(_state={"decision": "combat_play"}, _in_combat=True, legal={a: {"action": "choose_option", "args": {"option_index": a}} for a in (7, 8, 9, 10)})
    e, logits = {"cand_action": [7, 8, 9, 10]}, np.log(np.array([0.3, 0.6, 0.09, 0.01]))
    s = Search(None, k=4, worlds=4, z=1.0)
    s._world = lambda env, snap, room, seed, action: float(next(scores[action]))
    policy = [1.0, 2.0, 3.0, 4.0]  # action 8's scores in the four worlds
    for other, want in ((policy, 1), ([1.1, 1.9, 3.1, 4.0], 1), ([1.5, 2.6, 3.4, 4.5], 0)):  # equal, better by noise, clearly better
        scores = {8: iter(policy), 7: iter(other), 9: iter([0.0] * 4)}
        assert s.choose(env, e, logits) == want
    s.tau_fight = 0.02
    for more, want in ((0.01, 1), (0.02, 0)):  # log(0.6 / 0.3) = 0.69 against 0.5 and 1
        scores = {8: iter(policy), 7: iter([x + more for x in policy]), 9: iter([0.0] * 4)}
        assert s.choose(env, e, logits) == want
    s.tau_fight = 0.0
    scores = {8: iter(policy), 7: iter(policy[:2]), 9: iter(policy[:2])}  # the same after two worlds: no more copies
    assert s.choose(env, e, logits) == 1 and s.last[2].shape == (3, 2)
    assert s.last[0] == [1, 0, 2]  # the fourth has less than p_min
    assert s.choose(env, e, np.array([9.0, 0.0, 0.0, 0.0])) is None and s.stats["sure"] == 1
    s.temps, scores = (2.0, 1.0), {8: iter(policy[:2]), 7: iter(policy[:2]), 9: iter(policy[:2]), 10: iter(policy[:2])}
    assert s.choose(env, e, logits) == 1 and s.last[0] == [1, 0, 2, 3]  # logits / 2: the fourth has 6% now, not 1%
    s.temps, env._in_combat = (1.0, 1.0), False
    assert s.choose(env, e, logits) is None  # tau 0: outside fights the policy decides
    s.tau = 0.02
    for more, want in ((0.01, 1), (0.02, 0)):  # log(0.6 / 0.3) = 0.69 against 0.5 and 1
        scores = {8: iter([1.0] * 2), 7: iter([1.0 + more] * 2), 9: iter([0.0] * 2)}
        assert s.choose(env, e, logits) == want and s.last[2].shape == (3, 2)  # no dice on the way: two worlds are enough
    s.eps = 0.05  # every option: 0.58 against 0.022 for the one below p_min, log 3.28 against 3 and 3.5
    for more, want in ((0.06, 1), (0.07, 3)):
        scores = {8: iter([1.0] * 2), 7: iter([0.0] * 2), 9: iter([0.0] * 2), 10: iter([1.0 + more] * 2)}
        assert s.choose(env, e, logits) == want and s.last[0] == [1, 0, 2, 3]
    for hidden in ({"decision": "map_select"}, {"decision": "crystal_sphere"}, {"decision": "card_reward", "context": {"room_type": "Boss"}}):
        env._state = hidden  # what comes was rolled beforehand: a copy would show it
        assert s.choose(env, e, logits) is None


def test_two_copies_of_a_card_are_one_move():
    strike, defend = {"id": "STRIKE", "upgraded": False}, {"id": "DEFEND", "upgraded": False}
    hand = [{"index": i, **c} for i, c in enumerate((strike, strike, defend, {**strike, "upgraded": True}))]
    play = lambda i, *t: {"action": "play_card", "args": {"card_index": i, **({"target_index": t[0]} if t else {})}}
    legal = {1: play(0, 0), 2: play(1, 0), 3: play(1, 1), 4: play(2), 5: play(3, 0), 6: {"action": "end_turn"}}
    env = Real(_state={"decision": "combat_play", "hand": hand}, _in_combat=True, legal=legal)
    s = Search(None, k=4, worlds=2, p_min=0.0)
    s._world = lambda env, snap, room, seed, action: 0.0
    s.choose(env, {"cand_action": [1, 2, 3, 4, 5, 6]}, np.log([0.3, 0.25, 0.2, 0.12, 0.08, 0.05]))
    assert s.last[0] == [0, 2, 3, 4]  # not the second Strike at the same enemy
    env._state = {"decision": "card_select", "cards": hand}
    for one in (lambda i: {"action": "select_cards", "args": {"indices": str(i)}}, lambda i: {"toggle": i}):
        env.legal = {i: one(i) for i in range(4)}
        s.choose(env, {"cand_action": [0, 1, 2, 3]}, np.log([0.3, 0.3, 0.2, 0.2]))
        assert s.last[0] == [0, 2, 3]


def test_the_lesson_raises_the_move_that_scored_better():
    import sys
    import torch
    sys.path.insert(0, "scripts")
    from search_teach import goal_of
    lb = torch.log(torch.tensor([[0.6, 0.3, 0.1]] * 4))
    top = torch.tensor([[0, 1, -1], [0, 1, -1], [0, 1, -1], [-1, -1, -1]])
    score = torch.tensor([[5.0, 5.0, 0.0], [5.0, 5.04, 0.0], [5.0, 5.04, 0.0], [0.0, 0.0, 0.0]])
    noise = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.0]])
    goal, d = goal_of(lb, top, score, noise, tau=0.02, spread=0.1)
    assert torch.allclose(goal[0], lb[0]) and torch.allclose(goal[3], lb[3])  # nothing found, or not looked at: as before
    odds = lambda x: x[1] - x[0]
    assert torch.isclose(odds(goal[1]) - odds(lb[1]), torch.tensor(2.0), atol=1e-3)  # 0.04 / tau
    assert torch.isclose(odds(goal[2]) - odds(lb[2]), torch.tensor(1.0), atol=1e-3)  # as uncertain as moves differ: half of it
    assert goal[1, 0] < lb[1, 0] and abs(float(goal[1].exp().sum()) - 1) < 1e-5
    # --eps: a move the policy had unlearned comes back when it is worth it; empty places of the row (-1e9) stay empty
    lb = torch.log_softmax(torch.tensor([[0.0, -40.0, -1e9]] * 2), -1)
    top, score = torch.tensor([[0, 1, -1], [-1, -1, -1]]), torch.tensor([[5.0, 5.3, 0.0], [0.0, 0.0, 0.0]])
    with_, without = (goal_of(lb, top, score, torch.zeros(2, 3), tau=0.02, spread=0.1, eps=e)[0].exp() for e in (0.05, 0.0))
    assert with_[0, 1] > 0.99 and without[0, 1] < 1e-6 and with_[0, 2] == 0 and torch.allclose(with_[1], lb[1].exp())
