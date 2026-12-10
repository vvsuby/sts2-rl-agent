import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_entity import adapt_lr  # noqa: E402


def test_adapt_lr_moves_toward_target_and_is_bounded():
    assert adapt_lr(1e-4, kl=0.04, target=0.01) < 1e-4  # policy moved too far: smaller steps
    assert adapt_lr(1e-4, kl=0.0025, target=0.01) > 1e-4  # too timid: larger steps
    assert adapt_lr(1e-4, kl=0.01, target=0.01) == 1e-4
    assert adapt_lr(1e-4, kl=1e6, target=0.01) == 1e-4 / 1.5  # at most 1.5x per update
    assert adapt_lr(1e-4, kl=0.0, target=0.01, hi=1.2e-4) == 1.2e-4
