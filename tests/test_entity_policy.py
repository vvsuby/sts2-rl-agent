"""Token policy: entity view and model (no engine needed)."""

from __future__ import annotations

import json
from pathlib import Path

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


def test_model_scores_only_real_candidates():
    xs = [encode_entities(s, legal_actions(s)) for s in STATES.values() if legal_actions(s)]
    b = collate(xs)
    for size in SIZES:
        logits, value = EntityPolicy(**SIZES[size])(b)
        assert torch.isfinite(logits[b["cand_mask"]]).all() and (logits[~b["cand_mask"]] < -1e8).all()
        assert value.shape == (len(xs),)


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
