> [!NOTE]
> **Archived.** This was the README of the earlier pipeline (a Python re-implementation of the game, heuristic-bot BC, Stable-Baselines3 PPO). The current pipeline runs the real game engine; see the [main README](../../README.md).

<p align="center">
  <img src="https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/2868840/library_hero.jpg" alt="Slay the Spire 2 key art" width="100%">
</p>

<p align="center">
  <img src="https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/2868840/logo.png" alt="Slay the Spire 2" width="320">
</p>

<h1 align="center">STS2 RL Agent</h1>

<p align="center">
  <b>Climbing the Spire with reinforcement learning</b><br>
  Behavior cloning from a heuristic bot, then PPO fine-tuning, in a headless Python re-implementation of <i>Slay the Spire 2</i>.
</p>

<p align="center">
  <img alt="game: v0.111.1" src="https://img.shields.io/badge/game-v0.111.1-8b1e1e?style=for-the-badge">
  <img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white">
  <img alt="tests: 4,958 passing" src="https://img.shields.io/badge/tests-4%2C958%20passing-2e7d32?style=for-the-badge">
  <img alt="RL: BC + PPO" src="https://img.shields.io/badge/RL-BC%20%2B%20PPO-c9a227?style=for-the-badge">
  <img alt="fan project: unofficial" src="https://img.shields.io/badge/fan%20project-unofficial-4a4a4a?style=for-the-badge">
</p>

<p align="center">
  <a href="#why-this-is-hard">Why it is hard</a> ·
  <a href="#approach">Approach</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#attribution">Attribution</a>
</p>

---

A reinforcement learning agent that learns to play **Slay the Spire 2** end-to-end (combat, map, card rewards, events, shops, rest sites) through a headless Python simulator. The agent uses **Behavior Cloning** on a heuristic baseline followed by **PPO fine-tune** with action masking, reaching **~9.6% Act 1 win rate** in 1M environment steps — roughly 10× the sample efficiency of from-scratch RL on the same environment.

| At a glance | |
|---|---|
| **Game version** | v0.111.1 (Major Update #3) |
| **Characters in the simulator** | Ironclad · Silent · Defect · Necrobinder · Regent |
| **Trained so far** | Ironclad, Act 1 |
| **Best measured result** | 9.6% Act 1 win rate, BC + PPO (simulator as of game v0.106.1, 2026-05) |
| **Tests** | 4,958 passing with the decompile (2026-12-07) |

<p align="center">
  <img src="https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/2868840/1a373a95229aab0cfd97f553ecbe86092364bb9c/ss_1a373a95229aab0cfd97f553ecbe86092364bb9c.600x338.jpg" alt="Slay the Spire 2 screenshot" width="32%">
  <img src="https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/2868840/f3af7cb9693b9c4b6a7555227db3fef943db3992/ss_f3af7cb9693b9c4b6a7555227db3fef943db3992.600x338.jpg" alt="Slay the Spire 2 screenshot" width="32%">
  <img src="https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/2868840/c3db69efd984ef012ae85c5b426663720152f0a4/ss_c3db69efd984ef012ae85c5b426663720152f0a4.600x338.jpg" alt="Slay the Spire 2 screenshot" width="32%">
</p>

> [!NOTE]
> **Built on prior work.** This repository starts from the simulator scaffolding of [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent) and adds a BC + PPO learning pipeline on top of it. See [Attribution](#attribution) for what each side contributes.

---

## Why this is hard

Slay the Spire 2 is a single-agent **roguelike deck-builder** that combines three difficulty axes:

- **Long horizon, sparse reward** — a run is ~150–250 environment steps long, and the only "real" reward signal is win/loss on the final boss.
- **Combinatorial state** — the deck composition you build over the run interacts with hand draws, relics, enemy intents, and turn-order to produce a state space far too large to tabulate.
- **Decisions are not separable** — picking a card on floor 1 can decide whether you survive the floor-16 boss. There is no easy local objective.

As of 2025, no published RL agent has reliably cleared even Act 1 of STS1 or STS2 from raw observations; the only "winning" agents are pure heuristic search systems. This project explores whether a **heuristic-bootstrapped deep RL pipeline** can close that gap.

> [!NOTE]
> **Update (2026-12):** the sentence above is out of date. Since November 2026 there are RL agents (arXiv preprints), trained on the real game's own rules, that win complete runs: AlphaDefect ([arXiv:2611.31076](https://arxiv.org/abs/2611.31076), 62–80% at Ascension 10 across six characters) and a search-free transformer policy ([arXiv:2611.12088](https://arxiv.org/abs/2611.12088), about 80% at Ascension 0). This project has not been compared with them.

---

## Approach

```
   Heuristic bot           BC dataset            BC pretrain         RL fine-tune
+---------------+      +---------------+      +-------------+    +---------------+
| score fn      |      | (s, mask, a)  |      | MaskablePPO |    | PPO + reward  |
| 1-step look-  | ---> | 1,500 eps,    | ---> | imitation   | -> | shaping,      |
| ahead (deep-  |      | ~235K steps   |      | acc 98%     |    | action masks, |
| copy sim)     |      | streaming     |      | (CE loss)   |    | 1M timesteps  |
+---------------+      +---------------+      +-------------+    +---------------+
```

1. **Heuristic bot** — Hand-crafted score function in HP-equivalent units; values attacks/blocks/powers/sequence cards on a common scale. Optional **1-step lookahead** copies the canonical run-manager and simulates each candidate action one ply deeper, so the bot can prefer plays that lead to better follow-ups.
2. **Behavior cloning** — Collect 1,500 bot trajectories (winning + high-floor runs only), then train a `MaskablePPO`-compatible policy network with masked cross-entropy on the recorded `(obs, mask, action)` tuples.
3. **RL fine-tune** — Initialize PPO from the BC weights and train against the real environment with action masking and reward shaping. Conservative hyperparameters (`lr=1e-4`, `n_epochs=4`, `ent_coef=0.01`) keep PPO from overwriting the BC prior.

Key empirical findings:

| Stage | Win rate (500 eps stochastic) | Notes |
|---|---|---|
| Heuristic bot, no lookahead | 6.2% | baseline |
| Heuristic bot, with lookahead | ~10% | dataset ceiling |
| BC only | 2.2% | imitation acc 98% but stochastic sampling breaks the deterministic policy |
| **BC + PPO fine-tune (V13)** | **9.6%** | 1M timesteps; above the no-lookahead bot, level with the lookahead bot |
| PPO from scratch, same env | 5.9% | 10× more timesteps to reach lower number |

→ **BC alone underperforms the heuristic it imitates** (sampling noise on a near-determined policy), but **BC + RL fine-tune gets back to the level of the lookahead bot it imitates** (and above the no-lookahead bot) by giving PPO a non-random starting point in a sparse-reward environment.

> [!IMPORTANT]
> **Status of these numbers (2026-12-07 review):**
> - They date from 2026-05-27 (commit `a910f13`) and have not been re-measured since. Simulator and bot fixes made after that (2026-06-09 and 2026-12-07) change both the environment and the heuristic bot, so the current code will not reproduce them exactly.
> - The model rows are 500-episode evaluations with stochastic action sampling and no fixed torch seed (`scripts/evaluate_model.py`). For a 9.6% rate at n = 500 the 95% interval is roughly ±2.6 points, so 9.6% and ~10% are not distinguishable.
> - In the pipeline below the BC dataset is collected with the lookahead bot (`--lookahead`), which is why the fine-tuned policy is compared with that bot rather than with the weaker no-lookahead one.
> - Scope: Ironclad, Act 1 only. All numbers are simulator results, measured on this repository's Python re-implementation as it was for game v0.106.1, before the December 2026 update to v0.111.1; no real-game evaluation is included.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/vvsuby/sts2-rl-agent
cd sts2-rl-agent
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e ".[train,dev]"
```

Core dependencies are `gymnasium` and `numpy`. The `train` extra adds `stable-baselines3`, `sb3-contrib` and `torch`; the `dev` extra adds `pytest`. See `pyproject.toml`.

### 2. Decompile the game (needed for faithful rules)

The simulator reads card metadata (card tags, end-of-turn-in-hand effects, multiplayer-only flags) from `decompiled/MegaCrit.Sts2.Core.Models.Cards/` when it is imported, and the parity tests compare against the same files. Create the folder from your own copy of the game. The simulator targets game v0.111.1, but the card metadata reader and the parity tests were written against a v0.107.1 decompile (see [GAME_VERSIONS.md](../../GAME_VERSIONS.md)); the card changes after v0.107.1 are applied on top of it (`V0_111_1_METADATA_OVERRIDES` in `sts2_env/cards/reference_static_metadata.py`). A decompile of a newer game build gives newer metadata for the cards changed since v0.107.1, so some parity tests will not match it:

```bash
# Install ILSpy CLI
dotnet tool install -g ilspycmd

# Point at your STS2 install and decompile as a project (-p: one folder per namespace)
ilspycmd -p -o decompiled/ "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64\sts2.dll"
```

The `decompiled/` folder is **gitignored** (MegaCrit Games IP). Without it the code still runs, but the simulator prints a warning and plays by slightly different rules (some cards lose tags or end-of-turn effects, multiplayer-only cards enter the card pools), and 123 of the 4,958 tests fail (checked 2026-12-07, after the v0.111.1 update). Decompile first if you want to train, evaluate or compare numbers.

### 3. Train

```bash
# (a) collect a behavior cloning dataset from the heuristic bot
python scripts/collect_bc_dataset.py \
    --episodes 1500 --max-acts 1 --workers 2 --lookahead \
    --min-floor 12 --end-on-act-clear \
    --out output/bc_dataset_act1.npz

# (b) BC pretrain the policy
python scripts/bc_pretrain.py \
    --dataset output/bc_dataset_act1.npz \
    --epochs 10 --batch-size 256 \
    --out output/bc_pretrained.zip

# (c) PPO fine-tune from BC weights
python scripts/train_full_run.py \
    --total-timesteps 1000000 --n-envs 16 --max-acts 1 \
    --end-on-act-clear --reward-shaping \
    --lr 1e-4 --ent-coef 0.01 --n-epochs 4 \
    --include-deck-features --include-deck-upgrade-counts \
    --include-map-options --include-enemy-rich-features \
    --include-pile-contents --include-map-lookahead \
    --include-future-intents \
    --init-from output/bc_pretrained.zip \
    --output-dir output/run_v1
```

### 4. Evaluate / inspect

```bash
# 500-episode win-rate evaluation
python scripts/evaluate_model.py output/run_v1/final_model.zip \
    --max-acts 1 --episodes 500 --stochastic --end-on-act-clear \
    --reward-shaping --include-deck-features --include-deck-upgrade-counts \
    --include-map-options --include-enemy-rich-features --include-pile-contents \
    --include-map-lookahead --include-future-intents

# Step-by-step narration of one winning run
python scripts/narrate_episode.py output/run_v1/final_model.zip \
    --max-acts 1 --seed 10010 --end-on-act-clear \
    --reward-shaping --include-deck-features --include-deck-upgrade-counts \
    --include-map-options --include-enemy-rich-features --include-pile-contents \
    --include-map-lookahead --include-future-intents
```

---

## Repository layout

```
sts2-rl-agent/
├── sts2_env/           # Headless simulator + Gym environment
│   ├── core/             combat engine, hooks, RNG, damage pipeline
│   ├── cards/            577 cards (Ironclad, Silent, Defect, Necrobinder, Regent, colorless)
│   ├── powers/           260 powers (turn-effect, card-play, monster, etc.)
│   ├── monsters/         121 monsters across acts 1–3
│   ├── relics/           290 relics (combat, shop, event, boss)
│   ├── potions/          63 potions
│   ├── events/           per-act event scripts
│   ├── map/              Act 1 / 2 / 3 layouts and encounter pools
│   ├── run/              full-run state machine (RunManager)
│   ├── gym_env/          Gymnasium env, observation, action space, policy
│   └── heuristic_bot.py  hand-crafted score function + 1-step lookahead
├── scripts/            # Training, evaluation, dataset tooling
│   ├── train_full_run.py        PPO trainer (entry point)
│   ├── collect_bc_dataset.py    parallel heuristic-trajectory collection
│   ├── bc_pretrain.py           supervised BC step
│   ├── evaluate_model.py        win-rate / floor stats over N seeds
│   ├── bot_eval.py / bot_narrate.py  heuristic-only sanity checks
│   ├── narrate_episode.py       human-readable replay of one episode
│   └── audit_*.py               sim-vs-decompile metadata cross-checks
├── tests/              # ~5,000 unit + parity tests
└── docs/               # Reference tables, training notes
```

---

## Performance

| Metric | Value |
|---|---|
| Combat-only benchmark (`scripts/benchmark.py`, random policy, 1 process) | ~5,700 steps/sec, ~260 combats/sec ¹ |
| Full Act 1 run (random policy, 1 process) | ~25–50 runs/sec ¹ |
| Memory (single env) | ~150 MB |
| Memory (16 parallel envs) | ~2.4 GB |
| BC dataset collection (1,500 eps, lookahead, 2 workers) | ~90 min |
| BC pretrain (10 epochs, 256 batch, CPU) | ~5 min |
| PPO fine-tune (1M steps, 16 envs, GPU) | ~18 min |

¹ Re-measured 2026-12-07. This table used to list ~28,000 steps/sec and ~1,200 runs/sec; those were the upstream combat-only benchmark figures (`docs/legacy/TRAINING_GUIDE.md`), not full-run speeds.

---

## Attribution

This repository is a fork of [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), which provides the original simulator scaffolding, Gym integration, and a sizable fraction of the card / power / monster catalog. The upstream project is for research and educational purposes (no formal license specified).

### What this fork adds

- **Heuristic bot with 1-step combat lookahead** (`sts2_env/heuristic_bot.py`) — deepcopy-based `RunManager` simulation, ~2.8 ms/sim.
- **BC + PPO fine-tune pipeline** — `scripts/collect_bc_dataset.py`, `scripts/bc_pretrain.py`, plus tuned PPO config in `scripts/train_full_run.py`.
- **Streaming-write dataset collection** — bounded-memory parallel collection that survives 1,500 episodes with lookahead on 2 workers.
- **Card mechanic patches to game v0.106.1** (superseded by the v0.107.1 and v0.111.1 updates below), validated against the decompile: Cinder, Tremble, Dominate, DrumOfBattle, FightMe, Hemokinesis, Spite, Unrelenting, Colossus, Conflagration, Stoke, Break, ForgottenRitual. Added NotYet / Wither (v0.106.1 additions), removed Grapple (v0.106.1 deletion).
- **`NoEnergyGain` power** — required for an accurate `ExpectAFight` at the time; Expect a Fight no longer uses it after its v0.111.1 rework.
- **Act 1/2/3 map config rebuild** — upstream's act constants were carrying STS1 jetsam (e.g. Tanx/Maul appearing in Act 1 reward pools); these were sourced from v0.106.1 `Overgrowth.cs` / `Hive.cs` / `Glory.cs` directly (replaced by upstream's v0.107.1 map and act alignment in December 2026).
- **Simulator update to game v0.111.1 (December 2026)** — upstream's v0.107.1 alignment brought in as one squashed commit (its decompiled game source stays out of this repository's history), then the cards, relics, potions, monsters, encounters and events changed in Major Update #3 (v0.111.1), from the official patch notes and the Spire Codex changelog 1.4.0. Where the sources leave a behaviour open (for example the exact end-of-turn order around Doom, or the order in which Eidolon plays cards), the behaviour was inferred and has not been checked in the real game. The multiplayer-only cards added in v0.111.1 are not implemented. Observation sizes changed, so earlier models and BC datasets do not load.
- **Combat phase-tagged event log** — `combat._current_turn_phase` lets the narrator separate end-of-turn-in-hand effects (Wither/Burn), poison ticks, enemy actions, and next-turn-start effects (Mercury Hourglass, etc.) which previously all collapsed into one "END TURN" line.
- **`narrate_episode.py` improvements** — Neow option category tags, relic effect descriptions, "what card did Arcane Scroll give me" deck-diff, potion-generated card-choice option list, self-target play display fix, suspicion-filtered idle-end-turn diagnostic.

### Acknowledgments

The upstream `zhiyue/sts2-rl-agent` itself credits:

- **decapitate-the-spire** — STS1 headless simulator architecture
- **spire-codex** — STS2 data extraction
- **CommunicationMod** — bridge protocol reference
- **BaseLib-StS2** — STS2 modding base
- **Stable Baselines 3** — RL training framework

This fork stands on the shoulders of all of the above.

---

## License & disclaimer

Slay the Spire 2 © Mega Crit Games. The banner, logo and screenshots at the top of this page are the game's official Steam store assets, shown by link from Steam's servers and not stored in this repository — see the game on [Steam](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/). This project is for **research and educational purposes only** and is not affiliated with or endorsed by Mega Crit. The decompiled game source is **not redistributed** in this repository (see [Decompile the game](#2-decompile-the-game-needed-for-faithful-rules)); only mechanic descriptions and validation tests are included.

The upstream `zhiyue/sts2-rl-agent` does not specify an open-source license. This fork inherits the same "research / educational use" stance pending clarification from the upstream author.
