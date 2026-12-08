"""Token policy: entity view and model (no engine needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from sts2_env.game.entities import K, encode_entities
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


def test_model_scores_only_real_candidates():
    xs = [encode_entities(s, legal_actions(s)) for s in STATES.values() if legal_actions(s)]
    b = collate(xs)
    for size in SIZES:
        logits, value = EntityPolicy(**SIZES[size])(b)
        assert torch.isfinite(logits[b["cand_mask"]]).all() and (logits[~b["cand_mask"]] < -1e8).all()
        assert value.shape == (len(xs),)
