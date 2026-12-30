#!/usr/bin/env bash
# Trains with the settings of the published network's last stretch (what each is for: train_entity.py ppo --help, docs/EXPERIMENTS.md).
# For more than a last polish give it back the random moves it had before: --ent-coef 0.017 --keep-card 0.02 --keep-event 0.05
#   source env.sh                                                   (written by scripts/setup_sts2_cli.sh)
#   scripts/train.sh runs/mine 25e6 --init models/ironclad_a10.pt   go on from the published network, 25M steps
#   scripts/train.sh runs/mine 50e6 --resume                        go on with that run, up to 50M steps
#   scripts/train.sh runs/mine 25e6 --lr 3.5e-5 --muon 7e-5         from nothing. Never tried as a whole: the published network first learned to copy an
#                                                                   older one, and the settings changed on the way (docs/ENTITY_PIPELINE.md)
# Whatever follows the first two goes to train_entity.py; of an option given twice the last one counts. 72 engines and the trainer take
# about 25 GB of memory: --envs 32 on a smaller machine. Stop it with:  touch runs/mine/STOP   (it saves first).
# Checkpoints: runs/mine/ppo_<steps>.pt every 20 updates. The evaluations use the mean of eight of them: scripts/avg_ckpt.py OUT.pt A.pt B.pt ...
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 steps=$2; shift 2
exec "${PYTHON:-.venv/Scripts/python}" scripts/train_entity.py ppo --out "$out" --steps "$steps" --size teacher --ascension 10 \
  --envs 72 --engines-per-worker 4 --reuse-engine --priority high --overlap --alternate --play-on --infer-wait-ms 0 --infer-frac 0 --amp \
  --rollout 32768 --epochs 1 --minibatch 1024 --learn-share 0.5 --act-mean 20 --kl-stop 0.15 --lr 8.75e-6 --muon 1.75e-5 --save-every 20 \
  --gamma 1.0 --lam 0.95 --lam-fight 0.8 --ooc-chain --lam-ooc 0.95 --cut-fights --critic-pull 0.2 --aux-boss 0.1 \
  --ent-coef 0.010 --ent-coef-ooc 0.02 --floor 0 --keep 0.05 --keep-card 0 --keep-event 0 --floor-commit 0.4 \
  --shaping --rewards configs/rewards_promise_clear.json --commit-frac 0.25 --commit-start 0 --stall-turns 8 --obs-v3 --log-decks \
  --boss-restart 0.5 --restart-by-act --restart-learn 3 --restart-act-weights 2,2,2,2,1,2,1 "$@"
