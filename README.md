<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/title_dark.svg"><img src="docs/art/title_light.svg" alt="Pick a card. The agent builds the deck around it." width="860"></picture>
</p>
<p align="center">
  <a href="docs/DECKS.md#dominate"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_dominate_dark.svg"><img src="docs/art/card_dominate_light.svg" alt="Dominate" width="128"></picture></a>
  <a href="docs/DECKS.md#barricade"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_barricade_dark.svg"><img src="docs/art/card_barricade_light.svg" alt="Barricade" width="128"></picture></a>
  <a href="docs/DECKS.md#feel-no-pain"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_feel_no_pain_dark.svg"><img src="docs/art/card_feel_no_pain_light.svg" alt="Feel No Pain" width="128"></picture></a>
  <a href="docs/DECKS.md#demon-form"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_demon_form_dark.svg"><img src="docs/art/card_demon_form_light.svg" alt="Demon Form" width="128"></picture></a>
  <a href="docs/DECKS.md#rupture"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_rupture_dark.svg"><img src="docs/art/card_rupture_light.svg" alt="Rupture" width="128"></picture></a>
  <a href="docs/DECKS.md#perfected-strike"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_perfected_strike_dark.svg"><img src="docs/art/card_perfected_strike_light.svg" alt="Perfected Strike" width="128"></picture></a>
</p>

# sts2-rl-agent

A reinforcement learning agent for [Slay the Spire 2](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/) that builds its deck around a card you choose.

The agent plays complete Ironclad runs at Ascension 10. One transformer makes every decision, in combat and outside it. It is trained with PPO on the game's own code, which runs headlessly through [sts2-cli](https://github.com/wuhao21/sts2-cli). The trained model is included in this repository.

A run can start with a *key card*, for example Dominate or Barricade. The agent then looks for that card in rewards and shops, decides when to take it, and collects cards that have synergy with it. The card is never added to the deck for free. Without a key card the agent plays for the win alone.

## Results

Ironclad, Ascension 10, game version 0.115.0. A win is a run that clears all three acts.

| Key card | Runs | Wins | Win rate |
|---|---|---|---|
| None | 4,800 | 3,333 | 69.4% |
| 13 cards, 300 runs each | 3,900 | 2,649 | 67.9% |

Both rows use the model in `models/`, greedy play without search, and fixed seeds. They can be [reproduced](#evaluation) with one command each. Results for the individual cards are in the [deck guide](docs/DECKS.md#results-by-key-card).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/curve_dark.svg"><img src="docs/art/curve_light.svg" alt="Win rate by training steps: 34.7% at 365 million, 49.3% at 440 million, 69.4% at 640 million" width="860"></picture>

*Win rate without a key card during training, on the same 4,800 seeds.*

## Key cards

82 Ironclad cards can be used as the key card. The [deck guide](docs/DECKS.md) covers six common decks:

| Key card | Game plan | Highest synergy | Score | Win rate without → with |
|---|---|---|---|---|
| [Dominate](docs/DECKS.md#dominate) | Stack Vulnerable, then turn it into Strength | Offering | +2.8 | 49% → 54% |
| [Barricade](docs/DECKS.md#barricade) | Keep adding Block that no longer expires | Cascade | +3.8 | 58% → 64% |
| [Feel No Pain](docs/DECKS.md#feel-no-pain) | Gain Block by exhausting cards | Stoke | +7.9 | 49% → 61% |
| [Demon Form](docs/DECKS.md#demon-form) | Survive while Strength grows every turn | Unmovable | +3.6 | 56% → 64% |
| [Rupture](docs/DECKS.md#rupture) | Gain Strength from losing HP | Crimson Mantle | +10.4 | 45% → 61% |
| [Perfected Strike](docs/DECKS.md#perfected-strike) | High damage early, a moderate number of Strikes | Hellraiser | +7.5 | 48% → 52% |

The synergy score is the win rate a card adds to this deck minus what it adds to other decks, in percentage points. It separates cards that fit a deck from cards that are good everywhere. The last column is the win rate of these decks without and with that card. The scores come from 434,000 training runs that reached the bosses of Act 3.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/deck_dominate_dark.svg"><img src="docs/art/deck_dominate_light.svg" alt="Synergy scores of cards and relics in Dominate decks, and win rate by the number of Vulnerable cards" width="860"></picture>

Training runs contain random moves, so the win rates in this section are lower than those under [Results](#results). The data is observational: the agent chose the cards itself, and a high score does not prove that a card caused the wins.

## Installation

Requirements:

- Windows with [Git for Windows](https://gitforwindows.org). The commands below are for Git Bash.
- Slay the Spire 2 v0.115.0 from Steam. The version is in `release_info.json` in the game folder. Other versions are untested.
- Python 3.12 and a [.NET SDK](https://dotnet.microsoft.com/download), version 9 or later.
- An NVIDIA GPU for evaluation and training. Single runs also work on the CPU.

```bash
git clone https://github.com/vvsuby/sts2-rl-agent && cd sts2-rl-agent
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-train.txt \
  --extra-index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python -m pip install -e . --no-deps
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh
```

The last command clones sts2-cli next to this repository, applies the changes in `patches/`, copies the required libraries from the installed game and builds the engine. If the game is not in the default Steam folder, pass its location:

```bash
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh ../sts2-cli \
  "D:/Steam/steamapps/common/Slay the Spire 2"
```

The installation takes about 10 minutes and 3.5 GB of disk space. Afterwards, load the settings in every new shell:

```bash
source env.sh
```

To check the installation, run the tests, which takes a few minutes:

```bash
.venv/Scripts/python -m pytest -q tests/test_game_backend.py tests/test_entity_policy.py
```

## Usage

### Play a run

```bash
.venv/Scripts/python scripts/battle_log.py --card Rupture --seed 1002160
```

This plays one run and writes every decision to an HTML page in `output/logs`, with the probability of the chosen move and of the alternatives. An excerpt:

```
Seed 1002160: won on floor 49. Key card Rupture: taken on floor 7, 1 in the final deck.

Floor 7, act 1, Monster: HP 52/80, 22 gold, 18 cards
  Card reward: Anger, Setup Strike, Rupture [key card]
  → take Rupture 57% (next: take Anger 38%, take Setup Strike 3%)

Floor 22, act 2, Monster: HP 42/80, 42 gold, 24 cards
  Card reward: Fight Me!, Inferno+ [synergy], Uppercut
  → take Inferno+ 49% (next: take Fight Me! 48%, skip 1%)

Floor 36, act 3, Shop: HP 63/86, 572 gold, 31 cards
  Shop: Breakthrough (51 gold), Pillage (77 gold), ..., Crimson Mantle [synergy] (145 gold), ...
  → buy Crimson Mantle (145 gold) 80% (next: buy Power Potion (51 gold) 15%, remove a card (100 gold) 3%)
```

| Option | Meaning |
|---|---|
| `--card NAME [NAME]` | One or two key cards. Without it the agent plays without a key card. |
| `--cards` | List the cards that can be used. |
| `--seed SEED ...` | Seeds to play. Without it a random one. |

Rare cards are not offered in every run, so some runs end without the key card.

### Evaluation

```bash
# 4,800 runs without a key card, about 6 minutes on an RTX 4080 SUPER
.venv/Scripts/python scripts/eval_rules.py models/ironclad_a10.pt 4800 16 output/win_rate.json none

# compare with the recorded results, run by run
.venv/Scripts/python scripts/paired.py \
  results/eval/p20_temp_mean8_640e6_v115_dev4800.json output/win_rate.json

# 300 runs for each key card (the code calls a key card a promise)
.venv/Scripts/python scripts/eval_promise.py models/ironclad_a10.pt output/key_cards.jsonl.gz \
  --conds own --cards RUPTURE,DOMINATE --seeds 0:4800 --per-card 300
```

On a fresh installation the first command gave 3,332 wins. One of the 4,800 runs ended differently from the recorded ones.

### Training

```bash
scripts/train.sh runs/mine 25e6 --init models/ironclad_a10.pt
```

This continues from the published model for 25 million steps, which takes about an hour on a Ryzen 9 7950X with an RTX 4080 SUPER and 32 GB of memory. Add `--envs 32` if memory runs out. The training settings of the published model changed several times along the way, so a single command does not reproduce it from scratch. [ENTITY_PIPELINE.md](docs/ENTITY_PIPELINE.md#the-published-network) lists the settings of each stage.

## How it works

Every card, enemy, relic, potion and map node becomes one token. A transformer with 11.5 million parameters reads the tokens and scores each legal action. Training mixes full runs with fights that restart from saved positions in front of bosses and elites.

The agent only receives information that a player has. The order of the draw pile and the outcome of future rolls are hidden from it. The move patterns of the enemies are included, since players know them from experience.

`scripts/eval_search.py` adds search at decision time. It plays the most promising moves ahead in copies of the game in which all hidden information is shuffled again. With the model at 440 million steps, search raised the win rate from 48.2% to 63.7% over 600 runs.

## Repository layout

| Path | Content |
|---|---|
| `models/` | Trained model |
| `sts2_env/game/` | Engine client, environment, model and search |
| `scripts/` | Running, evaluating and training the agent |
| `patches/` | Changes to sts2-cli |
| `configs/` | Reward settings |
| `results/` | Raw evaluation results |
| `docs/DECKS.md` | Deck guide with synergy scores |
| `docs/REPORT.md` | Training notes: what helped and what did not |
| `docs/ENTITY_PIPELINE.md` | Observations, network and training pipeline |
| `docs/GAME_BACKEND.md` | The engine and how it was checked against the game |
| `docs/EXPERIMENTS.md` | Log of all experiments |
| `docs/legacy/` | Documentation of the earlier Python simulator |

## Acknowledgements

- [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), the project this repository is based on
- [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT), the headless engine
- [hmty-CHEN/AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public) (MIT), whose approach is used to read the move patterns of enemies
- [Spire Codex](https://spire-codex.com), the source of the human runs used for the first imitation learning
- [Nanum Pen Script](https://fonts.google.com/specimen/Nanum+Pen+Script) (SIL OFL), the font in the drawings
- Claude, which assisted with code, documentation and drawings

## Disclaimer

This is an unofficial fan project and is not affiliated with Mega Crit. Slay the Spire 2 belongs to Mega Crit. The repository contains no game files, no decompiled game code and no replays of other players; a copy of the game is required.
