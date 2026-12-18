# Measurements of 2026-12-18 (long12, `runs/long12/ppo_29492637.pt`, Ironclad, dev seeds 1,000,000+)

What the numbers behind the change of direction on this day are, and how to get them again.
All runs are greedy; "rolled" = the engine before the move-forecast change, "forecast" = after it.

| File | What | Result |
|---|---|---|
| `../../eval/l12_ppo_29492637_dev300_fixed.json` | A10, 300 runs, rolled | 36.53 floors, 1 win |
| `../../eval/l12_ppo_29492637_dev300_forecast.json` | A10, 300 runs, forecast | 36.52 floors, 1 win (-0.02, 95% CI -0.38..+0.34) |
| `l12_avg4_dev300.json`, `l12_avg16_dev300.json` | weights averaged over the last 4 / 16 checkpoints, A10, rolled | 36.13 / 36.51 floors: no gain |
| `l12_a0_dev300.json` | Ascension 0, rolled | 110 / 300 wins (36.7%), 46.20 floors |
| `l12_probe.json` | `scripts/probe_choices.py`, 100 runs, A10, rolled: the policy's probability at strategic decisions | Elite node when another is offered: mean 0.01%, taken 0 / 376. Smith when Rest is offered: 0 / 582. Card removal when affordable: median 0.07%, taken 2 / 611. 13.2% of decisions have one candidate |
| `rule_*.json` | `scripts/eval_rules.py`, A10, forecast: a fixed rule overrides the policy at one kind of decision | elite1 -1.24 floors, smith -0.98, remove -3.63, all three -4.97, all three + act-2 elites -5.15 (wins 1 -> 3) |
| `a0_rule_*.json` | the same at Ascension 0, forecast | none 105 / 300 wins; smith 132 (McNemar p = 0.004); all three + act-2 elites 132 (p = 0.015) |
| `audit_forecast.json` | `scripts/audit_actions.py`, 60 runs on the forecast engine | no engine error; forecast accuracy in docs/ENTITY_PIPELINE.md |

Reading: the investments a winning run needs (Smith, elites, removal) lower the return at Ascension 10, where
the model almost never wins and floors and boss milestones make up the return, and raise it at Ascension 0,
where the win reward counts. The model was only ever trained at Ascension 10 and gives these options a
probability near zero, so it cannot find out. Hence: training across ascensions and a small probability
floor on these options (train_entity.py, from long13).

`scripts/compare_habits.py` puts a style file next to AlphaDefect's released Ironclad network on the same
seeds (`../../eval/compare_v115/`, game v0.115.0): 2.5 elites in act 1 against our 0.7, 1.2 card removals per
run against 0.02, 6.9 upgrades at the act-2 boss against 3.4.

## Evening: where the time went, and the first hours of long14

Throughput (this PC, 40 engines unless noted; `runs/long14/log.jsonl` has `sps`, `collect_s`, `update_s`,
`ms_fwd`, `w_*` per update):

| What | Measured |
|---|---|
| Before: 32 engines | 1,100 steps/s; the engines used 1.7 CPU cores between them, the GPU sat at 51%, the main process at one full core |
| Engine, five whole runs played by the policy, 2,199 requests | 51.5 s; 74% of it in `play_card` calls that took 3.1 s each (the wait added on 12-16 for a kill still resolving ran its 200 rounds whenever fallen enemies waited to revive); 14% in fixed 200 ms sleeps after rest-site options |
| The same five runs after the engine changes | 8.5 s, the same 2,199 requests; the 60-run audit (`audit_fast_engine.json`) has the same numbers as `audit_v4.json` except one fewer rejected option in The Trial |
| Acting forward, 48 tokens, alone on the GPU | 0.7 ms for 4 rows, 0.85 for 8, 1.1 for 16, 1.85 for 40 |
| Collector on shared memory, overlap (the engines play during the update) | 1,900 to 2,120 steps/s, but the rollout comes from a policy one update old: KL per update 0.02 to 0.07 against a target of 0.006, one update skipped |
| The same, alternate (the engines wait during the update) | 1,750 to 1,900 steps/s, KL 0.001 to 0.003; this is what long14 runs with |
| 48 engines instead of 40 | no faster (the acting loop is the limit) |
| Engine not answering | 4 times in 62 updates, each a 36 s step; every case on entering a map node in act 3 (one known to be a shop, seed 805354447, Ascension 10, floor 38); 10 s since the timeout was shortened |

long14 by ascension, 11,108 fresh training runs between 20:50 and 21:45 (sampled policy, `runs/long14/decks/`):

| Ascension | Runs | Wins | Mean floor | Lost at the act 1 boss | at the act 2 boss | at the final boss(es) | Upgraded cards at the end |
|---|---|---|---|---|---|---|---|
| 0 | 221 | 24.0% | 42.4 | 4% | 17% | 39% | 12.1 |
| 2 | 254 | 29.9% | 41.8 | 5% | 18% | 31% | 10.0 |
| 4 | 464 | 20.7% | 39.8 | 7% | 21% | 31% | 9.4 |
| 6 | 1,965 | 16.0% | 38.9 | 6% | 19% | 31% | 8.9 |
| 7 | 2,584 | 12.8% | 38.2 | 7% | 20% | 32% | 7.3 |
| 8 (enemies harder to kill) | 2,178 | 7.5% | 35.1 | 12% | 22% | 25% | 6.1 |
| 9 (deadlier attacks) | 706 | 2.0% | 27.9 | 21% | 17% | 12% | 4.1 |
| 10 (two final bosses) | 1,128 | 0.2% | 27.6 | 23% | 18% | 12% | 4.1 |

Reading: up to Ascension 7 the final boss is where most runs end (a third of all runs); from Ascension 9 on
the runs end in acts 1 and 2. The step from 8 to 9 costs seven floors.

Smith and elites after the reward change (0.06 per upgraded card, 0.05 per relic, from update 72 of long14):
the policy's own probability of Smith where Rest is also offered and HP is at least half went from 1e-5 to
0.71 in 35 updates and settled between 0.2 and 0.5; an Elite node where another is offered: 0.2 to 0.4. Both
offsets of the keep-alive floor returned to 0. Card removal stayed near its 5% floor with a growing offset.

