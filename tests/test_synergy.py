"""The synergy score finds a planted pair, gives nothing to a card that is good everywhere, and pulls rare pairs to 0."""
import numpy as np
from scripts.synergy import fits, pairs, residual, shrink

def test_planted_pair():
    rng = np.random.default_rng(1); n = 60000; has = rng.random((n, 6)) < np.array([.3, .3, .3, .3, .01, .3])
    p = .4 + .10 * has[:, 1] + .12 * (has[:, 0] & has[:, 2])  # 1 is good in every deck, 2 only beside 0, 3 to 5 do nothing
    head = np.stack([np.zeros(n), rng.integers(0, 1000, n), rng.random(n) < p, np.full(n, 30), np.full(n, 20)], 1).astype(np.int32)
    run, items = np.nonzero(has); lift, other, raw, se, few, *_ = fits(*pairs(residual(head), items, np.bincount(run, minlength=n), 6, step=7000))
    assert abs(raw[0, 2] - 12) < 3 * se[0, 2] and abs(raw[2, 0] - 12) < 3 * se[2, 0]
    assert abs(lift[0, 1] - 10) < 2 and abs(raw[0, 1]) < 3 * se[0, 1]
    score, _ = shrink(raw, np.where(np.eye(6, dtype=bool), 1, se), ~np.eye(6, dtype=bool))
    assert score[0, 2] > 9 and abs(score[0, 4]) < abs(raw[0, 4])  # 4 is rare
