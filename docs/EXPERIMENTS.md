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
| 2026-12-22 | `runs/p5_cool` | from `p5_commit`'s mean of 10: learning rate at most 1e-4 with 65,536 decisions an update; stopped at 15M (the written rule said 24M) | mean of 10 on dev 2,400: 318 wins (13.3%), `p5_commit` 302, McNemar p=0.43; training wins at Ascension 10 flat at 9% | start of the next runs, not a proven step |
| 2026-12-23 | `runs/p6_fresh`, `p6_vf`, `p6_ent` | a new network of the same size: 8M decisions of teaching by `p5_cool` (`--teach`), then PPO with an anchor that fades over 10M; `p6_vf`: value loss a tenth, `p6_ent`: entropy bonus 0.3 times as well | dev 600 (teacher 79 wins, floor 41.2): taught 69, 40.8; after 9M of PPO 62, 39.0; `p6_vf` 39 and `p6_ent` 56 after 3M. In training (sampled play) wins fell from 9.6% to 2-4% | stopped by the training wins. Sampled and greedy play drift apart in a new network (AlphaDefect's too: 27 against 35 floors), so judge one by greedy evaluations |
| 2026-12-23 | eval, dev 1,200 | `p5_cool` (161 wins): mean of 21 / 36 checkpoints; 8 snapshots voting; card rewards skipped from 32 / 24 cards on | 165 / 135; 145; 124 / 56 | nothing to gain there |
| 2026-12-23 | engine `sts2-cli-1223b`, env | a card's forecast counts every strike, its block and the end of the turn; relic counters shown; a choice of a card inside a fight sees the fight (`60da6fa`, `7056133`) | end-of-turn HP loss exactly right 69 -> 84%, off by 3 or more 15.6 -> 2.3%; the old network with the new view: 300 wins of 2,400 against 318 (p=0.32) | all later training |
| 2026-12-23 | `runs/p7_s1` | from `p5_cool`: learning rate at most 2e-4, no anchor, 60% of runs in front of a boss, the last two bosses three times as often; 20M | dev 2,400: 315 wins against 318, floors -0.95 [-1.53, -0.39]; the last bosses better, the early acts worse | not the next start |
| 2026-12-23 | search in every fight (`scripts/eval_search.py`) | `p5_cool`; the best 3 moves tried in 4 re-rolled copies of the fight up to the next turn, the value head judges | first 600 dev seeds: 80 -> 122 wins (13.3 -> 20.3%, McNemar p<0.001), floors +2.93 [1.93, 3.92], 19 minutes on 48 workers; 250 saves in front of the last bosses: 45 -> 59 | the strongest player so far; for play and evaluation, too slow for training |
| 2026-12-23 | search as a teacher (`scripts/search_teach.py`) | `p5_cool` fitted to 104k searched decisions | 300 -> 334 wins on dev 0-2,399 (p=0.04), 339 -> 315 on 2,400-4,799 (p=0.20): 639 against 649 of 4,800 | dropped; one p of 0.04 on 2,400 runs is not a result |
| 2026-12-23 | `runs/p7_s2` | from `p5_cool`: learning rate at most 2e-4, no anchor, λ 0.9 instead of 0.95 in and outside fights, half of the runs in front of a boss as before; engine 1223b; 20M | dev 0-2,399: 363 wins against 300 (p=0.002); dev 2,400-4,799: 341 against 339. Together 704 against 639 of 4,800 (14.7 and 13.3%), floors down by 0.2 to 0.6 | the old network hardly moves; a win on the usual seeds is confirmed on fresh ones from now on |
| 2026-12-23 | search outside fights (`scripts/eval_search.py --rooms none --tau 0.02 --k 4 --worlds 4`) | `p7_s2`; up to 4 options of a card reward, rest site, shop or event are played on to the next map in 4 re-rolled copies, the value head judges, choice by log-probability + score / 0.02 | dev 0-599: 74 -> 107 wins (p=0.001), 156 s; dev 2,400-3,599: 163 -> 229 (p<0.001), 261 s. Together 237 -> 336 of 1,800 (13.2 -> 18.7%); floors +0.5, not certain | the value head knows better picks than the policy makes: train the picks on what the value says right behind them (`--lam-pick`, `--pick-gain`, `--pick-all`) |
| 2026-12-23 | `runs/p9_pick` | from `p7_s2`'s mean of 10: picks outside fights judged only by the change of the value right behind them (`--lam-pick 0`), else as `p7_s2`; 10M | dev 0-2,399: 344 wins against 363 (p=0.39); dev 2,400-4,799: 336 against 341. Together 680 against 704 of 4,800, floors equal | not adopted: the old network does not learn what the search finds with its own values. Card removal, dead since long12, came back to 5-10% of offers in training (largest offset), not in greedy play |
| 2026-12-23 | search in fights and outside (`scripts/eval_search.py --rooms Boss,Elite,Monster --tau 0.02 --k 3 --worlds 4`) | `p7_s2`; both searches of the rows above at once, 1,319 s for 600 runs | dev 0-599: 74 -> 174 wins (12.3 -> 29.0%, p<0.001), floors +3.33 [+2.25, +4.40]; act-1 boss 86 -> 92%, act-2 boss 72 -> 84% passed | the two gains multiply; one set of 600 seeds, to be repeated on fresh ones |
| 2026-12-23 | `runs/p8_critic` | from scratch (AdamMuon 6e-4, 32,768 decisions per update), advantages from `p7_s2`'s frozen values (`--critic`); stopped at 3M | dev 0-599 at 2.62M decisions: 10.2 +-0.3 floors, 62 runs lost on floor 2 | not adopted: with gamma 1 a frozen value that expects competent play later makes putting off free; the policy only defended in front of the last enemy up to the 200-turn limit. Answer: `--stall-turns 8` (a fight without a new low of the enemies' HP for 8 turns is lost), AlphaDefect's idea, own code |
| 2026-12-23 | `runs/p8_zero` (runs on) | from scratch, the same without `--critic` | dev 0-599 at 2.62M decisions: 20.3 +-0.4 floors, 6% reach act 3, no run lost before floor 4 (AlphaDefect's Ironclad there: 18.6 floors, their file) | on par with the reference; goes on with `--stall-turns 8` |
| 2026-12-23 | `runs/p10_critic` | the taught new network (`p6_teach` 7.66M, 11.5%), advantages from `p7_s2`'s frozen values (`--critic`, lambda 0.9, picks by the one-step rise), `--stall-turns 8`; 3M steps | dev 0-2,399: 253 wins (mean of 4 checkpoints) and 257 (last), rule was 360; dev 0-599 against its start: 69 -> 66 wins, floors -0.07 +-0.55 | not adopted: it does not fall as `p6_ent` and `p6_vf` did, nor does it take over what the search finds with the same values |
| 2026-12-23 | `runs/p8_zero`, from 2.62M to 16.4M decisions, then stopped | from scratch, with `--stall-turns 8` (no fight ran into it) | dev 0-599: 22.2 +-0.4 floors at 5.24M (reference 21.8, mean of its 5 evaluations around), 25.5 +-0.5 at 10.49M (26.8, 9 evaluations), 27.5 +-0.4 at 15.68M (31.1, 10 evaluations); act 3 reached by 8%, 15%, 16% (2%, 10%, 22%); at 15.68M 26% of the runs die at the first act's boss and 26% at the second's | on par up to 5M, then falling behind, 3.6 floors at 15.7M: it had stopped going to Elites at about 6M (p 1e-4 and below), see the row on `--floor-own` |
| 2026-12-23 | `--floor-own 0.005` (`spare` in `scripts/train_entity.py`) | the offset of `--floor` and the policy raced each other: every forced try that went wrong pushed the option's own logit down, the offset followed, and at its limit of 20 the option was gone in training and in greedy play. `p8_zero`: an Elite at p 1e-7 from about 1M decisions on. The line `p5_cool` to `p7_s2`: card removal, offset 20, p below 1e-3, 0 of 61 offers taken | a shop decision as a bandit, 45 updates: own log-probability below -9 without the rule, about -6 with it; once the option pays, 28 updates later -4.6 without, -0.3 with it | below that own share an option is no longer pushed down, only up. In `p8_own` (`p8_zero` once more from scratch, stopped at 1.97M) the offset of an Elite settled at 3.2 and its own log-share at about -6, but twice it dipped to -12 within two updates: replaced by `--keep` (`raised` in `sts2_env/game/entity_model.py`), a floor under the probability itself, no offset to follow anything, and greedy play is the network's own choice |
| 2026-12-23 | `--priv-critic`: `draw_order` in `sts2_env/game/client.py` | the engine sends 0 for a list that did not change (STS2_DELTA); the client put back the piles but not the draw order | the privileged critic saw the draw order in 84 of 230 states with a draw pile; all 230 after the fix, and in real play the next hand held the five cards announced 79 times of 79. No run had used it before; the policy's output is the same with and without it | fixed `f9a97a2` |
| 2026-12-23 | `runs/p8_keep` (runs on, engine `sts2-cli-1223c`) | from scratch: `p8_zero`'s settings with `--keep 0.05` for `--floor`, `--stall-turns 8`, `--priv-critic`, `--epochs 2 --minibatch 4096` | dev 600: 2.62M 19.9 ±0.4 floors, act 3 4% (`p8_zero` 20.3 ±0.4, 6%; reference 18.6, 1%); 5.24M 23.5 ±0.4, 12%, 1 win (22.2, 8%; paired +1.32 [+0.40, +2.23]; reference 21.8, 2%); 10.49M 27.9 ±0.4, 20% (25.5, 15%; paired +2.42 [+1.39, +3.48]; reference 26.8, 10%); from 2.62M on with `--restart-act-weights 4,4,1,0,1,3,1 --cut-fights` (the next two rows). About 3,200 decisions a second (`p8_zero` 4,700: the second pass keeps the GPU busy). Rule set before: back to the plain settings if it is more than 1 floor behind `p8_zero` at both 10.5M and 16.4M | main line |
| 2026-12-23 | `--cut-fights`: a fight's credit ends with the fight (AlphaDefect's `combat_fight_boot`) | 16 rollouts of one fixed policy of the old line, 898,317 fight decisions, policy gradient along simple features of a candidate, advantages worked out both ways | the same direction (correlation 0.96, no feature moved by more than 1.8 standard errors), noise squared 0.75 of before, signal^2 / noise^2 1.91 -> 2.47; spread of the advantage over a fight's last 20 decisions 0.366 -> 0.241 | used by `p8_keep` from 2.6M on; `fight_end` in the log: a fight's last step on average, below 0 dragging on pays |
| 2026-12-23 | starts in front of Elites: `--restart-act-weights` with a5, a6, a7 | the game's own save at a map choice with an Elite among its nodes; a run that starts there goes into the Elite | `p8_zero` met Elites only by its own choice of path, lost, stopped going (p 1e-4 at 6M) and never learned to beat them; about 37% of AlphaDefect's practice fights are Elites | used by `p8_keep` from 2.6M on, `elite_pass` in the log |
| 2026-12-23 | the update once more: `encode` (`sts2_env/game/entity_model.py`) in place of nn.TransformerEncoder's forward, pieces of 2 x 96^3 samples x tokens^2 | the free GPU, 32,768 samples x 2 passes of one checkpoint | 6.95 s; pieces twice as large 6.2 s, four times 6.4 s; with `encode` too 5.15 s; the step is the same within what two runs of the same code differ by (cosine 0.993 against 0.995); a forward for play (12 rows) 0.66 -> 0.57 ms, logits within 0.001 | used from 5.3M of `p8_keep` on: an update 5.3 s, collecting 3.4 s, about 3,600 decisions a second |
| 2026-12-23 | `--practice 0.5` (`runs/p8_prac`): half the workers play only single fights from saves (`PRACTICE_MIX`), each judged on its own, the other half whole runs from the first floor, as AlphaDefect does; against starts in front of bosses and Elites that play on (`p8_keep`) | both from the same state at 5.31M to 10.49M, then dev 2,400 (engine `sts2-cli-1223c`) | 26.64 floors, act 3 15.0% against 27.76, 20%: -1.12 floors (standard error 0.26) | not used for now; it had only `p7_s2`'s boss saves to begin with. Try again once the network wins |
| 2026-12-23 | the mean of the last 2 / 3 saved networks (1.3M decisions apart) of `p8_keep` at 10.49M | dev 2,400 | 28.31 / 28.65 floors against 27.76 for the last one: +0.55 / +0.89 (standard error 0.25) though they are 0.7M / 1.3M decisions older on average | one saved network pays about two floors for the noise of its last updates; play with a mean, compare with the reference without |
| 2026-12-23 | search outside fights on the young network (`p8_keep` at 10.49M: every option tried in a copy, judged by its own value, tau 0.02) | dev 600 | 27.96 floors against 27.94 (+0.02 [-0.92, +0.98]), 3 wins against 0; the old line had gained 5.5 points | its picks are as good as its values: no use yet for `--pick-gain --pick-all` |
| 2026-12-23 | both searches again (`scripts/eval_search.py --rooms Boss,Elite,Monster --tau 0.02 --k 3 --worlds 4 --first 2400`) | `p7_s2` on 600 seeds no choice was made on, 1,427 s | seeds 2,400-2,999: 79 -> 164 wins (13.2 -> 27.3%, p<0.001), floors +4.03 [+2.99, +5.04]; act-1 boss 88 -> 93%, act-2 boss 73 -> 87% passed, runs that reach floor 48 66 -> 83%, of those won 20 -> 33% | confirmed; both sets together 153 -> 338 of 1,200 (12.8 -> 28.2%) |
