"""Mean of the weights of several checkpoints of one run (train_entity.save format).

    python scripts/avg_ckpt.py OUT.pt CKPT [CKPT ...]      (from the repository root)

Floating-point tensors are averaged; anything else is taken from the last checkpoint.

Why: the choices outside the fights swing from update to update (the mean probability of an Elite node went
from 0.20 to 0.60 between two segment evaluations of long14, and dev 300 at Ascension 10 from 40.54 to 37.83
floors with the same number of wins). The mean of the last 10 numbered checkpoints (1.38M steps apart) played
39.61 floors against 37.83 for the last one alone (+1.78, se 0.84; 12-20, results/eval/l14_avg10_269972038_dev300.json)."""
import sys

import torch

out, paths = sys.argv[1], sys.argv[2:]
cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
keys = list(cks[-1]["state"])
assert all(list(c["state"]) == keys for c in cks), "the checkpoints do not hold the same tensors"
n = max(len(c["state"].get("alive_bias", ())) for c in cks)
for c in cks:  # a run that went on after an option joined entities.KEEP_ALIVE: its offset was 0 before
    if n:
        v = c["state"]["alive_bias"]
        c["state"]["alive_bias"] = torch.cat([v, v.new_zeros(n - len(v))])
state = {}
for k in keys:
    v = cks[-1]["state"][k]
    state[k] = (sum(c["state"][k].double() for c in cks) / len(cks)).to(v.dtype) if v.is_floating_point() else v.clone()
torch.save({"config": cks[-1]["config"], "state": state, "meta": {"mean_of": paths}}, out)
far = max(float((cks[0]["state"][k].double() - cks[-1]["state"][k].double()).abs().max()) for k in keys if cks[-1]["state"][k].is_floating_point())
print(f"{out}: mean of {len(paths)} checkpoints, {len(keys)} tensors, largest |first - last| in one weight {far:.4f}, "
      f"alive_bias {[round(float(x), 3) for x in state['alive_bias']] if 'alive_bias' in state else None}")
