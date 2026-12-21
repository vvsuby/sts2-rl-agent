"""Start a fork of a training run for a one-change comparison: <out>/last.pt holds the weights of a chosen
checkpoint with the source run's optimizer moments and controller state (ascension curriculum, KL average),
its counters at 0, and <out>/boss_saves is a copy of the source run's. Every fork of one source then starts
from the same place and draws the same training seeds; train it with --resume (train_segments.sh does).

    python scripts/fork_run.py runs/long14 runs/p2_control runs/long14/ppo_389639550.pt

Without the copy a fork would start its curriculum at Ascension 0 (long14's stood at 9) and play no boss
restarts until new saves had piled up."""
import os
import shutil
import sys

import torch

src, out = sys.argv[1], sys.argv[2]
weights = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(out)  # not over an existing run
ck = torch.load(os.path.join(src, "last.pt"), map_location="cpu", weights_only=False)
if weights:
    w = torch.load(weights, map_location="cpu", weights_only=False)
    assert w["config"] == ck["config"], "the checkpoint is of another model size"
    ck["state"] = w["state"]
m = ck["meta"]
ck["meta"] = {**m, "steps": 0, "update": 0, "episodes": 0,
              "forked_from": {"run": os.path.basename(src), "at_steps": m.get("steps"),
                              "weights": os.path.basename(weights) if weights else "last.pt"}}
torch.save(ck, os.path.join(out, "last.pt"))
shutil.copytree(os.path.join(src, "boss_saves"), os.path.join(out, "boss_saves"))
asc = (m.get("state") or {}).get("asc", {})
print(f"{out}: weights {ck['meta']['forked_from']['weights']}, optimizer {'yes' if 'opt' in ck else 'no'}, "
      f"curriculum frontier {asc.get('frontier')}, kl_ema {(m.get('state') or {}).get('kl_ema')}, "
      f"{len(os.listdir(os.path.join(out, 'boss_saves')))} boss-save files")
