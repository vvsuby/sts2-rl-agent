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

# Spire Buildaround

A reinforcement learning agent for [Slay the Spire 2](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/) that builds its deck around a card you choose.

The agent plays complete Ironclad runs at Ascension 10. One transformer makes every decision, in combat and outside it. It is trained with PPO on the game's own code, which runs headlessly through [sts2-cli](https://github.com/wuhao21/sts2-cli). The trained model is included in this repository.

Before a run you can name a *key card*, for example Dominate or Barricade. The agent then looks for that card in rewards and shops, decides when to take it, and takes cards that have synergy with it somewhat more often. The card is never added to the deck for free. Without a key card the agent simply plays to win.

<p align="center">
  <a href="docs/video/rupture_1002160.mp4"><img src="docs/video/rupture_1002160.webp" alt="The agent in the Steam version of the game: it takes Rupture as a card reward, buys Crimson Mantle in a shop and defeats the last boss" width="720"></a>
</p>

*Scenes from a won run with Rupture as the key card, played by the agent in the Steam version of the game. The caption shows the chosen action with its probability, followed by the next two alternatives. The [full recording](docs/video/rupture_1002160.mp4) is 45 minutes long (57 MB download).*

## Results

Ironclad, Ascension 10, game version 0.115.0. A win is a run that clears all three acts.

| Key card | Runs | Wins | Win rate |
|---|---|---|---|
| None | 4,800 | 3,341 | 69.6% |
| 13 cards, 300 runs each | 3,900 | 2,649 | 67.9% |

Both rows use the model in `models/` on fixed seeds, with greedy play (always the move with the highest probability) and without search. The commands are under [Evaluation](#evaluation). Results for the individual cards are in the [deck guide](docs/DECKS.md#results-by-key-card).

With a key card, that card was in the final deck in 41% of the runs, compared with 12% on the same seeds without one. The decks contained 0.2 more cards with synergy on average.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/curve_dark.svg"><img src="docs/art/curve_light.svg" alt="Win rate by training steps: 34.7% at 365 million, 49.3% at 440 million, 69.4% at 640 million" width="860"></picture>

*Win rate without a key card during training, on the same 4,800 seeds, before the corrections of the engine described below.*

### Comparison with the Steam version

The results come from a headless engine that runs the game's own code without its graphics. To check that it follows the same rules as the game, 37 complete runs were played in both at the same time. A [mod](real_game/README.md) repeats every action of the agent on the screens of the Steam version. After each action, a script compares the state of both games: deck, piles, relics, enemies, map, rewards, shops and all random number generators.

Three errors in the engine were found and corrected. If a relic asks the player to choose cards at the start of a turn, the game first carries out the other effects of that moment, for example extra energy. The engine asked too early. After the shop relic Wing Charm was bought, later card rewards were not those of the game. And if the event Battleworn Dummy paid a potion while every potion slot was taken, the engine asked which potion to give up only after the next room had been chosen. With the corrected engine, all 37 runs are identical from the first to the last of their 23,048 actions.

The first 27 runs are the first 14 evaluation seeds, the six decks shown in the deck guide and seven others, six of them chosen for rare relics. The other ten were chosen for the events and encounters that were still missing. Together the runs came across all 62 events and 85 of the 87 encounters. Cards, relics and options that did not come up in them are only covered by [other checks](docs/GAME_BACKEND.md).

## Key cards

82 Ironclad cards can be used as the key card. The [deck guide](docs/DECKS.md) covers six common decks:

| Key card | Game plan | Card with the highest synergy | Score | Win rate without → with |
|---|---|---|---|---|
| [Dominate](docs/DECKS.md#dominate) | Stack Vulnerable, then turn it into Strength | Offering | +2.8 | 49% → 54% |
| [Barricade](docs/DECKS.md#barricade) | Keep adding Block that no longer expires | Cascade | +3.8 | 58% → 64% |
| [Feel No Pain](docs/DECKS.md#feel-no-pain) | Gain Block by exhausting cards | Stoke | +7.9 | 49% → 61% |
| [Demon Form](docs/DECKS.md#demon-form) | Survive while Strength grows every turn | Unmovable | +3.6 | 56% → 64% |
| [Rupture](docs/DECKS.md#rupture) | Gain Strength from losing HP | Crimson Mantle | +10.4 | 45% → 61% |
| [Perfected Strike](docs/DECKS.md#perfected-strike) | High damage early, a moderate number of Strikes | Hellraiser | +7.5 | 48% → 52% |

The synergy score is the win rate a card adds to this deck minus what it adds to other decks, in percentage points. It separates cards that fit a deck from cards that are good everywhere. The last column is the win rate of these decks without and with that card. The scores come from 434,000 training runs that reached the bosses of Act 3.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/deck_dominate_dark.svg"><img src="docs/art/deck_dominate_light.svg" alt="Synergy scores of cards and relics in Dominate decks, and win rate by the number of Vulnerable cards" width="860"></picture>

These win rates cannot be compared with those under [Results](#results). They come from training runs with random moves and from earlier versions of the network, and they count only runs that reached the bosses of Act 3. The data is observational: the agent chose the cards itself, and a high score does not prove that a card caused the wins.

## Installation

Requirements:

- Windows with [Git for Windows](https://gitforwindows.org). The commands below are for Git Bash.
- Slay the Spire 2 v0.115.0 from Steam. The version is in `release_info.json` in the game folder. Other versions are untested.
- Python 3.12 and a [.NET SDK](https://dotnet.microsoft.com/download), version 9 or later.
- An NVIDIA GPU for evaluation and training. Single runs also work on the CPU.

```bash
git clone https://github.com/vvsuby/spire-buildaround && cd spire-buildaround
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-train.txt \
  --extra-index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python -m pip install -e . --no-deps
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh
```

The last command clones sts2-cli next to this repository, applies the changes in `patches/`, copies the required libraries from the installed game and builds the engine. It also downloads the .NET 9.0.7 runtime to `../.dotnet9` and writes `env.sh`. If the game is not in the default Steam folder, pass its location:

```bash
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh ../sts2-cli \
  "D:/Steam/steamapps/common/Slay the Spire 2"
```

The script does not update an engine that was built by an earlier version of this repository. Delete that folder first, or pass a new one.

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

This plays one run and writes every decision to an HTML page in `output/logs`, with the probability of the chosen move and of the next two alternatives. An excerpt:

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

The key card is not offered in every run. In a test with eight cards, common ones were offered in almost 90% of the runs, uncommon ones in about 60% and rare ones in about 25%. In 59% of the 3,900 runs above, the final deck did not contain the key card.

### Evaluation

```bash
# 4,800 runs without a key card, about 6 minutes on an RTX 4080 SUPER
.venv/Scripts/python scripts/eval_rules.py models/ironclad_a10.pt 4800 16 output/win_rate.json none

# compare with the recorded results, run by run
.venv/Scripts/python scripts/paired.py \
  results/eval/published_model_dev4800.json output/win_rate.json

# 300 runs for each of 13 key cards (the code calls a key card a promise), about 5 minutes
.venv/Scripts/python scripts/eval_promise.py models/ironclad_a10.pt output/key_cards.jsonl.gz \
  --conds own --seeds 0:4800 --per-card 300 --cards RUPTURE,BODY_SLAM,FEEL_NO_PAIN,DEMON_FORM,\
PERFECTED_STRIKE,JUGGLING,VICIOUS,BARRICADE,CORRUPTION,SECOND_WIND,BURNING_PACT,OFFERING,DOMINATE
```

The recorded results come from a fresh installation. A repetition can differ in single runs, because the network processes several runs at once and its rounding depends on which ones. In one check, one of the 4,800 runs ended differently. The last command prints the win rate for each card. With a different list of cards, each card gets other seeds, so its result changes.

Both evaluations run 44 copies of the engine at once. If memory is short, use fewer with `EVAL_GPU=16` in front of the first command and `--engines 16` for the key cards.

### Training

```bash
scripts/train.sh runs/mine 25e6 --init models/ironclad_a10.pt
```

This continues from the published model for 25 million steps, which takes about an hour on a Ryzen 9 7950X with an RTX 4080 SUPER and 32 GB of memory. Add `--envs 32` if memory runs out. The training settings of the published model changed several times along the way, so a single command does not reproduce it from scratch. [ENTITY_PIPELINE.md](docs/ENTITY_PIPELINE.md#the-published-network) lists the settings of each stage.

## How it works

Every card, enemy, relic, potion and map node becomes one token. A transformer with 11.5 million parameters reads the tokens and scores each legal action. About half of the training runs start from saved positions in front of bosses and elites and are then played to the end.

The agent only receives information that a player has. The order of the draw pile and the outcome of future rolls are hidden from it. The move patterns of the enemies are included, since players know them from experience.

`scripts/eval_search.py` adds search at decision time. It plays the most promising moves ahead in copies of the game in which all hidden information is shuffled again. With the model at 440 million steps, search raised the win rate from 48.2% to 63.7% over 600 runs (`--rooms Boss,Elite,Monster --k 3 --worlds 4 --tau 0.02`).

## Repository layout

| Path | Content |
|---|---|
| `models/` | Trained model |
| `sts2_env/game/` | Engine client, environment, model and search |
| `scripts/` | Running, evaluating and training the agent |
| `patches/` | Changes to sts2-cli |
| `configs/` | Reward settings |
| `real_game/` | Mod that plays the agent's runs in the Steam version for the comparison |
| `results/` | Raw evaluation results |
| `docs/DECKS.md` | Deck guide with synergy scores |
| `docs/REPORT.md` | Training notes: what helped and what did not |
| `docs/ENTITY_PIPELINE.md` | Observations, network and training pipeline |
| `docs/GAME_BACKEND.md` | The engine and how it was checked against the game |
| `docs/EXPERIMENTS.md` | Log of all experiments |
| `docs/video/` | Recording of a run in the Steam version |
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
