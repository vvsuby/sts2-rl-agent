<p align="center">
  <img src="https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/2868840/library_hero.jpg" alt="Slay the Spire 2 key art" width="100%">
</p>

<h1 align="center">STS2 RL Agent</h1>

<p align="center">
  <b>Learning full runs of <i>Slay the Spire 2</i> on the real game engine</b><br>
  Entity-token transformer · behaviour cloning on human replays · PPO teacher · distilled student for home GPUs
</p>

<p align="center">
  <img alt="game: v0.115.0" src="https://img.shields.io/badge/game-v0.115.0-8b1e1e?style=for-the-badge">
  <img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-3776ab?style=for-the-badge&logo=python&logoColor=white">
  <img alt="engine: sts2-cli" src="https://img.shields.io/badge/engine-sts2--cli-4a4a4a?style=for-the-badge">
  <img alt="fan project: unofficial" src="https://img.shields.io/badge/fan%20project-unofficial-4a4a4a?style=for-the-badge">
</p>

---

The agent plays complete Ironclad runs at Ascension 10 (combat, map, card rewards, events, shops, rest sites). It runs on the game's own code through a headless engine ([sts2-cli](https://github.com/wuhao21/sts2-cli), MIT), so the rules are the game's rules, not a re-implementation.

## Status

| Stage | Result | Date |
|---|---|---|
| Behaviour cloning, teacher (6.2M params) | validation accuracy 0.582; A10 Ironclad, 20 runs: **0 wins, mean floor 7.85** | 2026-12-08 |
| PPO teacher at Ascension 10 only (long1 to long12, ~0.58B decisions) | A10 Ironclad, dev 300: **36.5 of 49 floors, 1 win**; the same network wins 35% at Ascension 0 | 2026-12-18 |
| PPO teacher across ascensions with a 5% floor on Smith / elites / removal (long13, 5M decisions) | A10 Ironclad, dev 300: 34.8 floors, 1 win (-1.7 floors against long12: the learner pushed the floored options back down) | 2026-12-18 |
| The same with observation v4 and a small reward per upgraded card and relic (long14 to long16) | A10 Ironclad, 2,400 dev runs: 10.7% wins | 2026-12-22 |
| Learner fixed, commitment cards (p5, p7) | 4,800 dev runs: 14.7% wins, 41.5 floors | 2026-12-23 |
| A fresh 11.5M-parameter network taught by the last one, then PPO with small steps (`p20_temp`) | 4,800 dev runs: 13.6% at the start, 28.7% after 165M decisions, **42.1% (45.1 of 49 floors) after 340M** | 2026-12-24, still training (72 engines, ~6,300 decisions/s on a Ryzen 9 7950X + RTX 4080 SUPER) |
| The same network at 140M with look-ahead in fights and at card / event choices | 600 dev runs: **39.5%**, the network alone 26.7% on the same seeds | 2026-12-24 |
| Distilled student (4.1M params) | not started | — |

These are early numbers. Published agents reach 62–92% at Ascension 10 (AlphaDefect, [arXiv:2611.31076](https://arxiv.org/abs/2611.31076); SpireNet, [arXiv:2612.14299](https://arxiv.org/abs/2612.14299)); this project is still below them. Checkpoints trained before 2026-12-18 also saw the enemies' true future rolls: see *Enemy moves* below.

## Pipeline

```
 human replays          behaviour cloning        PPO (teacher)          distillation (student)
 (Spire Codex, A10  -->  11.5M-param entity -->  on the real engine, --> 4.1M params, teacher labels
  wins, no mods)         transformer             KL anchor to BC         the states the student visits
```

- **Model** — every card, enemy, enemy move, relic, potion and map node is its own token; a pre-LN transformer reads them, and each legal action is scored from the tokens it points at. Details: [docs/ENTITY_PIPELINE.md](docs/ENTITY_PIPELINE.md).
- **Enemy moves** — each enemy token is followed by its current move and a forecast from the monster's own pattern: fixed follow-ups up to three turns ahead, and where a roll decides, every move it can land on with its chance. The roll itself is never read, so the policy knows what a player who knows the monster knows (the rule of AlphaDefect and SpireNet). Until 2026-12-18 the engine rolled the moves ahead on a copy of the game's RNG, which a human player cannot see; results from before that date are not comparable.
- **Seen by the policy** — hand, deck, where each card's copies are (draw / discard / exhaust pile, without the draw order), every number and keyword the engine reports for a card, relics, potions, the route ahead. Nothing a player cannot open on screen.
- **Training** — PPO on full runs, with fresh runs spread over ascensions around the highest one still won often enough, and a small probability floor that keeps an Elite path, Smith and card removal from dying out. Why: [results/diag/20261218](results/diag/20261218/README.md).
- **Pointless moves masked** — e.g. Blood Potion or resting at full HP.
- **Teacher → student** — the large teacher learns on a big GPU; the small student is distilled from it so an RTX 3060/4060 can train and run it.

## Quick start (Windows, Git Bash)

Needs Slay the Spire 2 v0.115.0 (Steam, main branch; for v0.111.1 see `scripts/setup_sts2_cli.sh`), Python 3.12, a .NET 9+ SDK, and an NVIDIA GPU for training.

```bash
git clone https://github.com/vvsuby/sts2-rl-agent && cd sts2-rl-agent
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python -m pip install -e . --no-deps
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh   # builds the engine, installs .NET 9.0.7, prints env vars
export STS2_CLI_DIR=...  STS2_DOTNET=...  PYTHONUTF8=1
.venv/Scripts/python -m pytest -q tests/test_game_backend.py tests/test_entity_policy.py
```

Training commands, the engine patch and the replay tooling are in [docs/ENTITY_PIPELINE.md](docs/ENTITY_PIPELINE.md) and [docs/GAME_BACKEND.md](docs/GAME_BACKEND.md).

## What is and is not in this repository

| In git | Not in git |
|---|---|
| code, engine patch, tests, docs | game files and decompiled game source |
| | human replays and the BC dataset (other players' data) |
| | trained weights (not published for now) |

## Layout

```
sts2_env/game/        engine client, environment, entity tokens, transformer policy  (current pipeline)
scripts/              train_entity.py (bc / ppo / distill / eval), replay tooling, setup_sts2_cli.sh
patches/              patches for sts2-cli fec723a, one on top of the other: fec723a, fast (holds priv), search, tokens, replay, rules, v115
tests/                test_game_backend.py, test_entity_policy.py (+ simulator tests)
docs/                 ENTITY_PIPELINE, GAME_BACKEND, game reference tables
docs/legacy/          the earlier Python-simulator pipeline and its notes
sts2_env/ (rest)      earlier Python re-implementation of the game (legacy)
```

## Earlier work in this repository

Before December 2026 this project trained on a Python re-implementation of the game with heuristic-bot behaviour cloning and Stable-Baselines3 PPO (9.6% Act 1 win rate in that simulator). That README and its notes are kept in [docs/legacy/](docs/legacy/SIMULATOR_README.md).

## Attribution

- [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent) — the original simulator scaffolding this repository started from (no license specified).
- [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT) — the headless engine.
- [hmty-CHEN/AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public) (MIT) — the walk over the monster state machine used for enemy moves.
- [Spire Codex](https://spire-codex.com) — human replays used for behaviour cloning (not redistributed).

## License & disclaimer

Slay the Spire 2 © Mega Crit Games. The banner above is the game's Steam store art, linked from Steam's servers and not stored here. This project is for **research and educational purposes only** and is not affiliated with or endorsed by Mega Crit. No game files or decompiled game source are distributed. The upstream `zhiyue/sts2-rl-agent` does not specify an open-source license; this fork keeps the same research / educational-use stance.
