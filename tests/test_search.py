"""Combat search: a copy of the fight plays on to the next turn's first move."""
import torch

from sts2_env.game.search import Search


class Shell:
    """The env around a copied fight: each step goes to the next of these states."""
    states = [{"decision": "combat_play", "round": 1}, {"decision": "card_select"}, {"decision": "combat_play", "round": 1},
              {"decision": "card_select"}, {"decision": "combat_play", "round": 2}, {"decision": "combat_play", "round": 2}]
    _won, _in_combat, total_floor, at = False, True, 17, 0

    @property
    def _state(self):
        return self.states[self.at]

    def step(self, action):
        self.at += 1
        return None, 1.0, False, False, {}

    def entities(self):
        return {"cand_action": [0, 1]}


def test_a_copy_plays_through_card_choices():
    s = object.__new__(Search)
    s._forward = lambda e: (torch.tensor([1.0, 0.0]), 5.0)
    s.max_rollout, shell = 60, Shell()
    score, restart = s._rollout(shell, 0)
    assert shell.at == 4  # through both choices (they carry no round), to the first move of round 2
    assert score == 4 * 1.0 + 5.0 and not restart
    s.max_rollout = 2  # cut off while a choice is open: that engine cannot rebuild the next copy
    assert s._rollout(Shell(), 0)[1]
