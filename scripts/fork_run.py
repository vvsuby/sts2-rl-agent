"""Start a fork of a training run for a one-change comparison: <out>/last.pt holds the weights of a chosen
checkpoint with the source run's optimizer moments and controller state (ascension curriculum, KL average),
its counters at 0, and <out>/boss_saves is a copy of the source run's. Every fork of one source then starts
from the same place and draws the same training seeds; train it with --resume (train_segments.sh does).

    python scripts/fork_run.py runs/long14 runs/p2_control runs/long14/ppo_389639550.pt

Without the copy a fork would start its curriculum at Ascension 0 (long14's stood at 9) and play no boss
restarts until new saves had piled up.

    python scripts/fork_run.py runs/long14 runs/p2_hl runs/long14/ppo_389639550.pt --hl-bins 160 [--hl-range -4,12]

gives the fork HL-Gauss value heads that start at the scalar critic's values (entity_model.hl_from_scalar);
Adam starts over for their last layers only. Train it with the same --hl-bins / --hl-range.

    python scripts/fork_run.py runs/long14 runs/p2_priv runs/long14/ppo_389639550.pt --priv

adds the privileged critic's layers (EntityPolicy priv; their residual starts at zero, so the values start as
the plain critic's) with Adam's moments at zero for them only. Train it with --priv-critic.

    python scripts/fork_run.py runs/p2_noanc runs/p6_fresh --fresh

starts a new network of the same shape (random weights, no moments) that keeps only the source run's curriculum and
boss saves. Train it with --teach and --anchor <the teacher>."""
import os
import shutil
import sys

import torch

args = sys.argv[1:]
fresh = "--fresh" in args
if fresh:
    args.remove("--fresh")
hl = {}
if "--hl-bins" in args:
    i = args.index("--hl-bins")
    hl["hl_bins"] = int(args[i + 1])
    del args[i:i + 2]
if "--hl-range" in args:
    i = args.index("--hl-range")
    hl["hl_range"] = [float(x) for x in args[i + 1].split(",")]
    del args[i:i + 2]
for layers in ("priv", "gain"):  # --gain: the layers of train_entity --pick-gain, added the same way
    if "--" + layers in args:
        args.remove("--" + layers)
        hl[layers] = True
src, out = args[0], args[1]
weights = args[2] if len(args) > 2 else None
os.makedirs(out)  # not over an existing run
ck = torch.load(os.path.join(src, "last.pt"), map_location="cpu", weights_only=False)
if weights:
    w = torch.load(weights, map_location="cpu", weights_only=False)
    assert w["config"] == ck["config"], "the checkpoint is of another model size"
    ck["state"] = w["state"]
if fresh:
    from sts2_env.game.entity_model import EntityPolicy
    model = EntityPolicy(**ck["config"], **hl)
    ck["state"], ck["config"], hl = model.state_dict(), model.config, {}
    ck.pop("opt", None)
    ck["meta"]["state"].pop("kl_ema", None)  # how far the old network moved per update says nothing about this one
if hl:
    from sts2_env.game.entity_model import EntityPolicy
    model = EntityPolicy(**ck["config"], **hl)
    names = [n for n, _ in model.named_parameters()]
    before = {k: tuple(v.shape) for k, v in ck["state"].items()}
    model.load_state_dict(ck["state"])  # scalar heads become HL heads; the privileged layers keep their start
    ck["state"], ck["config"] = model.state_dict(), model.config
    if "opt" in ck:  # one group, every parameter in model order (train_entity: nothing frozen in these runs)
        o = ck["opt"]
        old = [n for n in names if n in before]  # the privileged layers are registered last (EntityPolicy)
        assert len(o["param_groups"]) == 1 and o["param_groups"][0]["params"] == list(range(len(old))) \
            and names[:len(old)] == old, "frozen parameters, or new layers that are not last?"
        o["param_groups"][0]["params"] = list(range(len(names)))  # new layers: no state yet, Adam starts them at 0
        for i, n in enumerate(old):
            if before[n] != tuple(ck["state"][n].shape):
                o["state"].pop(i, None)  # Adam starts this one over (step 0, zero moments)
m = ck["meta"]
ck["meta"] = {**m, "steps": 0, "update": 0, "episodes": 0,
              "forked_from": {"run": os.path.basename(src), "at_steps": m.get("steps"),
                              "weights": "a new network" if fresh else os.path.basename(weights) if weights else "last.pt"}}
torch.save(ck, os.path.join(out, "last.pt"))
shutil.copytree(os.path.join(src, "boss_saves"), os.path.join(out, "boss_saves"))
asc = (m.get("state") or {}).get("asc", {})
print(f"{out}: weights {ck['meta']['forked_from']['weights']}, optimizer {'yes' if 'opt' in ck else 'no'}, "
      f"{'changed: ' + str(hl) + ', ' if hl else ''}"
      f"curriculum frontier {asc.get('frontier')}, kl_ema {(m.get('state') or {}).get('kl_ema')}, "
      f"{len(os.listdir(os.path.join(out, 'boss_saves')))} boss-save files")
