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
