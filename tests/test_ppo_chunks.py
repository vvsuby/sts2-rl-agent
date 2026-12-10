import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_entity import chunks


def test_chunks_keep_every_sample_and_respect_budget():
    data = [{"obs": {"tok_type": [0] * (300 if i % 50 == 0 else 60)}} for i in range(512)]
    parts = chunks(list(range(512)), data, budget=512 * 96 * 96)
    assert sorted(j for p in parts for j in p) == list(range(512))
    for p in parts:
        t = max(len(data[j]["obs"]["tok_type"]) for j in p)
        assert len(p) == 1 or len(p) * t * t <= 512 * 96 * 96
    assert len(chunks(list(range(400)), [{"obs": {"tok_type": [0] * 60}}] * 400)) == 1  # typical batch: one piece
