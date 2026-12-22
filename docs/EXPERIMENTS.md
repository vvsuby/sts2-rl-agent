# Experiment protocol

Rules that keep the numbers in `paper/` honest, and the commands that produce them.

## Seeds

| Use | Seeds | Where |
|---|---|---|
| training | drawn from 10,000,000 up | `train_entity.py` workers (`TRAIN_SEED_MIN`) |
| **dev** pool | `1000000 + i` | choosing checkpoints, settings, ablation directions |
| **test** pool | `2000000 + i` | only numbers that go in the paper, run once per final model |

Never pick a checkpoint or a setting by looking at test-pool results. Compare models on the same seeds
(paired), and say how many seeds.

## Long runs

```powershell
# detached: survives closing the terminal; stop cleanly with New-Item runs\<name>\STOP
powershell -File scripts/launch_detached.ps1 ppo --out runs/<name> --resume <training options>
```

Each run folder holds:

| File | Content |
|---|---|
| `meta.jsonl` | one line per start/resume: all options, code commit (and whether it was dirty), engine commit, game DLL hash, library versions, GPU |
| `log.jsonl` | one line per update: decisions, speed, wins/floor of the last 200 runs, losses, RAM / free RAM / engines / GPU memory |
| `tb/` | the same numbers for TensorBoard: `.venv/Scripts/tensorboard --logdir runs` |
| `last.pt` | model + optimizer after the latest update (written atomically); `--resume` continues from it |
| `<kind>_<decisions>.pt` | a kept checkpoint every `--save-every` updates |

The run stops itself (checkpoint kept) when free RAM falls below `--min-free-gb` (default 3).

## Evaluation and statistics

```bash
T=".venv/Scripts/python scripts/train_entity.py"
$T eval --ckpt runs/<name>/last.pt --pool dev  --episodes 200  --out results/eval/<name>_dev.json
$T eval --ckpt runs/<name>/last.pt --pool test --episodes 1000 --out results/eval/<name>_test.json

S=".venv/Scripts/python scripts/paper_stats.py"
$S table   results/eval/*_test.json --tex paper/tables/main.tex     # win % (Wilson 95%), mean floor (bootstrap 95%)
$S compare results/eval/a_test.json results/eval/b_test.json       # paired: exact McNemar on wins, bootstrap on floors
$S curves  runs/a runs/b --smooth 10 --out paper/figures/curves.pdf
$S selftest
```

How many runs: at a 10% win rate, 1,000 runs give a 95% interval of about ±1.9 points; 200 runs about ±4.2.

## Experiment log

Add one row per run you intend to report or that changed a decision.

| Date | Run | What changed | Dev result | Decision |
|---|---|---|---|---|
| 2026-12-08 | `runs/teacher` | PPO teacher from BC, 16 engines, anchor 0.1, shaping | stopped at 2.71M decisions (RAM); training-window floor 7.0 → 10.6 | resume with the fixed engine prefetch |
| 2026-12-08 | eval, dev 100 | BC vs PPO at 2.71M | BC 0 wins, floor 8.21 [7.60, 8.86]; PPO 0 wins, floor 14.50 [13.3, 15.7]; paired +6.29 [+4.91, +7.66] | PPO works; continue |
| 2026-12-08 | env | no-op event options blocked; Crystal Sphere (every option a no-op in the engine) ends the run as an engine error | 6 → 0 step-limit runs | engine gap to look at in sts2-cli |
| 2026-12-22 | learner | `--amp` kept using the weights from before the update (autocast's weight cache); fixed in `0647b8b` | same rollout, one update at lr 2e-4: policy moved by KL 0.0173 while the log said 0.0006; fixed 0.0023 and 0.0023, critic error lower | every `--amp` run from 12-11 (long1) to 12-22 (P2) was trained with it; compare new runs only with runs after the fix |
| 2026-12-22 | `runs/p5_commit` | from `p2_noanc`'s mean of 10: half of the fresh runs commit to 1-2 random cards (half of those start with one), +0.06 the first time a committed card is played in a fight; learner with the `--amp` fix; 20.5M decisions | mean of 10 on dev 2,400 without commitments: 302 wins (12.6%), floor 41.82; `p2_noanc` 257 (10.7%), 41.79; wins McNemar p=0.017, floors +0.03 [-0.52, +0.58] | strongest model so far. Training wins at Ascension 10 stood at 7.3-7.9% from 4M on and no update size gains anything on unseen runs (`runs/p2/gain_*.json`), so: half the learning rate with twice the data (`p5_cool`), then a new network (`p6_fresh`) |
