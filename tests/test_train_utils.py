import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import train_entity  # noqa: E402
from train_entity import adapt_lr  # noqa: E402


def test_adapt_lr_moves_toward_target_and_is_bounded():
    assert adapt_lr(1e-4, kl=0.04, target=0.01) < 1e-4  # policy moved too far: smaller steps
    assert adapt_lr(1e-4, kl=0.0025, target=0.01) > 1e-4  # too timid: larger steps
    assert adapt_lr(1e-4, kl=0.01, target=0.01) == 1e-4
    assert adapt_lr(1e-4, kl=1e6, target=0.01) == 1e-4 / 1.5  # at most 1.5x per update
    assert adapt_lr(1e-4, kl=0.0, target=0.01, hi=1.2e-4) == 1.2e-4


def test_swap_waits_for_a_reader_and_gives_up_without_raising(tmp_path, monkeypatch):
    tmp, path = tmp_path / "a.json.1.tmp", tmp_path / "a.json"
    tmp.write_text("new")
    path.write_text("old")
    real, calls = os.replace, []

    def busy(a, b):  # Windows: a worker has the file open for the first two tries
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError
        real(a, b)
    monkeypatch.setattr(train_entity.time, "sleep", lambda s: None)
    monkeypatch.setattr(train_entity.os, "replace", busy)
    train_entity.swap(str(tmp), str(path))
    assert path.read_text() == "new" and not tmp.exists() and len(calls) == 3

    def held(a, b):
        raise PermissionError
    tmp.write_text("newer")
    monkeypatch.setattr(train_entity.os, "replace", held)
    train_entity.swap(str(tmp), str(path))  # never free: the old file stays and the trainer goes on
    assert path.read_text() == "new" and not tmp.exists()
