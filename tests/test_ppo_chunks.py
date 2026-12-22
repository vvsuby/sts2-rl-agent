import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import numpy as np
from train_entity import ATTN_BUDGET, chunks


def test_chunks_keep_every_sample_and_respect_budget():
    n_tok = np.where(np.arange(512) % 50 == 0, 300, 60)
    parts = chunks(np.random.permutation(512), n_tok, budget=512 * 96 * 96)
    assert len(parts) > 1 and sorted(j for p in parts for j in p) == list(range(512))
    for p in parts:
        t = int(n_tok[p].max())
        assert len(p) == 1 or len(p) * t * t <= 512 * 96 * 96
    typical = np.full(2048, 60)
    n = ATTN_BUDGET // 60 ** 2  # samples of the typical length that fit into one piece
    assert [len(p) for p in chunks(np.arange(n), typical)] == [n]
    assert [len(p) for p in chunks(np.arange(n + 1), typical)] == [n, 1]
