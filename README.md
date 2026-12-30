<h1 align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/title_dark.svg"><img src="docs/art/title_light.svg" alt="Spire Buildaround" width="860"></picture>
</h1>
<p align="center">
  <a href="docs/DECKS.md#dominate"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_dominate_dark.svg"><img src="docs/art/card_dominate_light.svg" alt="Dominate" width="128"></picture></a>
  <a href="docs/DECKS.md#barricade"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_barricade_dark.svg"><img src="docs/art/card_barricade_light.svg" alt="Barricade" width="128"></picture></a>
  <a href="docs/DECKS.md#feel-no-pain"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_feel_no_pain_dark.svg"><img src="docs/art/card_feel_no_pain_light.svg" alt="Feel No Pain" width="128"></picture></a>
  <a href="docs/DECKS.md#demon-form"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_demon_form_dark.svg"><img src="docs/art/card_demon_form_light.svg" alt="Demon Form" width="128"></picture></a>
  <a href="docs/DECKS.md#rupture"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_rupture_dark.svg"><img src="docs/art/card_rupture_light.svg" alt="Rupture" width="128"></picture></a>
  <a href="docs/DECKS.md#perfected-strike"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_perfected_strike_dark.svg"><img src="docs/art/card_perfected_strike_light.svg" alt="Perfected Strike" width="128"></picture></a>
</p>

A tutor for [Slay the Spire 2](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/). It reviews your single-player Ironclad runs by the deck you wanted to build.

You name your *key card*, the card the deck was meant to be built around. The tutor reads the record that the game keeps of every run and rebuilds your deck, relics, potions and HP after each floor. An agent then finishes the run from there many times for each of your options: the cards offered after a fight, the relics offered by an Ancient, and what to do at a rest site. It also plays your fights again. The review shows which choices and which fights cost the run the most chances of winning with that deck.

The agent is a neural network trained on the game's own code, which runs without graphics through [sts2-cli](https://github.com/wuhao21/sts2-cli). It can also [play by itself](#play-a-run), with or without a key card. The trained model is included in this repository.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/review_dark.svg"><img src="docs/art/review_light.svg" alt="Review of a run with Rupture as the key card, lost on floor 48: the chance to win after every floor, with any deck and with Rupture in the deck. Three choices are marked in red: Taunt instead of Rupture on floor 20, an upgrade on floor 42, and Expect a Fight instead of Brand on floor 43" width="860"></picture>

*Review of [`examples/rupture.run`](examples/rupture.run), a run of an earlier version of the agent with Rupture as the key card. Rupture was offered once, on floor 20, and passed over for Taunt. By wins alone that was no mistake: the agent wins 88% of the runs after Taunt and 85% after Rupture. But after Taunt it wins only 33% with Rupture in the deck. The red lines show how far the better option would have led.*

A review contains

- the chance to win after every floor: how often the agent still wins the run from there, and how often it does so with the key card in the deck,
- the card rewards after fights, the relics offered by an Ancient and the rest sites, with the share of runs won for each option,
- every fight: how much HP you had left, and how much the agent has left on average from the same position.

A choice is not marked just because the agent would have chosen differently. It is marked if another option clearly wins more often when the run is finished many times. A fight is marked only if the agent rarely ends it as badly, because one fight can go wrong by bad luck alone. While the key card is on offer or in the deck, only wins with that card count, so a card that fits your deck can be right even if the agent would rather build something else.

[How a run is reviewed](docs/TUTOR.md) describes the method and how it was checked.

## Limits

- Only single-player Ironclad runs can be reviewed. The agent has been tested at Ascension 10. Reviews of other ascension levels have not been checked.
- The percentages are the agent's chances, not yours. If you fight differently, a different choice can be right for you.
- Shops, events, the route and single moves in a fight are not judged.
- Enemies, events and rewards after a choice are drawn anew, because you could not know them either.
- Large mistakes are found, small ones often are not. In simulated cases, a choice that costs 10 points was marked in 79 to 97% of the cases, and one that costs 5 points in 20 to 69%. One point is one percent of the runs.
- Weaker versions of the agent win more often when they follow its [advice on cards](docs/TUTOR.md#advice-with-and-without-the-key-card). Whether the reviews help human players has not been tested.

## Installation

Requirements:

- Windows with [Git for Windows](https://gitforwindows.org). The commands below are for Git Bash.
- Slay the Spire 2 from Steam. Everything here was made for version 0.115.0; the version of a game is in `release_info.json` in its folder. With another version the setup script prints a note and goes on, but the engine may not build, and the results may no longer hold.
- Python 3.12 and a [.NET SDK](https://dotnet.microsoft.com/download), version 9 or later.
- An NVIDIA GPU for reviews, evaluation and training. On the CPU, only [playing single runs](#play-a-run) is practical.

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

The installation takes about 10 minutes and about 4.5 GB of disk space, 3.5 GB of it for the Python packages. Afterwards, load the settings in every new shell:

```bash
source env.sh
```

To check the installation, run the tests, which takes a few minutes:

```bash
.venv/Scripts/python -m pytest -q tests/test_game_backend.py tests/test_entity_policy.py
```

## Usage

### Review a run

```bash
.venv/Scripts/python scripts/review.py last --card Rupture
```

`last` is your newest single-player Ironclad run, whether it was finished or abandoned. Only the first profile of the game is read. Runs from a Steam Deck or another PC are found as well once Steam has copied them to this PC. The path of any other `.run` file works too; [`examples/rupture.run`](examples/rupture.run) is one to try. The review is written to `output/reviews` as an HTML page:

<p align="center">
  <img src="docs/art/review_page.png" alt="Part of a review page. Floor 20: Rupture, the key card, 85%, Molten Fist+ 37%, no card 37%, Taunt, which was taken, 33%. Rupture would have been better by 52 points. Floor 43: Brand 44%, Infernal Blade 27%, no card 27%, Expect a Fight, which was taken, 22%. Brand would have been better by 22 points" width="640">
</p>

*Part of the page for `examples/rupture.run`. The numbers on the right are the probabilities with which the agent would have chosen each option.*

For a run that reached Act 3, a review takes about 15 minutes on an RTX 4080 SUPER with `--engines 72`, which needs 32 GB of memory. It takes longer with fewer engines.

| Option | Meaning |
|---|---|
| `--card NAME` | The key card. Without it, choices are judged by wins alone. |
| `--first N` | Runs played for every option (default 60). |
| `--again N` | Upper limit of extra runs per option when a choice looks like a mistake (default 900). |
| `--engines N` | Copies of the game engine that run at once (default 44). Use fewer if memory is short. |

### Find habits

```bash
.venv/Scripts/python scripts/habits.py
```

This looks at all your Ironclad runs at Ascension 10. The page `output/reviews/habits.html` shows in which rooms the chance to win went down, which cards you take or pass over too often, and how your fights compare with the agent's. With `--engines 72`, plan for about an hour for 90 runs.

| Option | Meaning |
|---|---|
| `--ascension N` | Ascension level of the runs (default 10). |
| `--no-rooms` | Leave out the rooms, which take the longest. |
| `--engines N` | As above. |

### Play a run

```bash
.venv/Scripts/python scripts/battle_log.py --card Rupture --seed 1001984
```

This plays one run and writes every decision to an HTML page in `output/logs`, with the probability of the chosen move and of the next two alternatives. An excerpt:

```
Seed 1001984: won on floor 49. Key card Rupture: taken on floor 14, 1 in the final deck.

Floor 14, act 1, Shop: HP 27/80, 246 gold, 17 cards
  Shop: Dismantle (76 gold), ..., Havoc (50 gold), Rupture [key card] (36 gold), ...
  → buy Rupture (36 gold) 95% (next: remove a card (100 gold) 4%, buy Weak Potion (49 gold) 0%)

Floor 29, act 2, Elite: HP 67/80, 308 gold, 22 cards
  Card reward: Tremble, Blood Wall, Crimson Mantle [synergy]
  → take Crimson Mantle 100% (next: skip 0%, take Tremble 0%)

Floor 33, act 2, Boss (Kaiser Crab): HP 71/80, 36 gold, 24 cards
  Card reward: Tear Asunder, Dark Embrace, Brand [synergy]
  → take Brand 57% (next: take Tear Asunder 41%, skip 2%)
```

| Option | Meaning |
|---|---|
| `--card NAME [NAME]` | One or two key cards. Without it the agent plays without a key card. |
| `--cards` | List the cards that can be used. |
| `--seed SEED ...` | Seeds to play. Without it, a random seed is used. |

## The agent

Before a run you can name a key card, for example Dominate or Barricade. The agent then looks for that card in rewards and shops, decides when to take it, and takes cards that have synergy with it slightly more often. The card is never added to the deck for free. Without a key card the agent simply plays to win.

<p align="center">
  <a href="docs/video/rupture_1002160.mp4"><img src="docs/video/rupture_1002160.webp" alt="The agent in the Steam version of the game: it takes Rupture as a card reward, buys Crimson Mantle in a shop and defeats the last boss" width="720"></a>
</p>

*Scenes from a won run with Rupture as the key card, played in the Steam version of the game by an earlier version of the model (640 million training steps, where one step is one decision). The caption shows the chosen action with its probability, followed by the next two alternatives. The [full recording](docs/video/rupture_1002160.mp4) is 45 minutes long (57 MB download).*

### Results

Ironclad, Ascension 10, game version 0.115.0. A win is a run that clears all three acts.

| Key card | Runs | Won | Won with the key card in the final deck |
|---|---|---|---|
| None | 4,800 | 3,902 (81.3%) | |
| 82 cards, 600 runs each | 49,200 | 39,409 (80.1%) | 20,902 (42.5%) |
| None, with [search](#search) | 1,200 | 1,051 (87.6%) | |
| 12 cards, 100 runs each, with search | 1,200 | 1,048 (87.3%) | 546 (45.5%) |

The key card is not offered in every run, so the last column is much lower than the win rate. The final deck contained it in 86% of the runs if the card was common, in 54% if it was uncommon and in 26% if it was rare. Over all 82 cards that is 52%, compared with 18% on the same seeds without a key card. Without a key card, the agent won 15.4% of the same runs with that card in the final deck. The rest of the deck hardly changes: on average it contained 0.1 more cards with synergy. Raising the score of a card directly, without telling the agent, gets that card played as often and costs 0.5 points less, but does not bring the cards with synergy ([comparison](docs/REPORT.md#limitations)).

Without search, the model in `models/` always chose the move with the highest probability. None of these seeds was used for training or for comparing models. The standard error is 0.6 points for the runs without a key card, 0.2 points for the difference between the first two rows and 1.0 points for the runs with search. The commands are under [Evaluation](#evaluation), and the results for the single cards are in the [deck guide](docs/DECKS.md#results-by-key-card).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/curve_dark.svg"><img src="docs/art/curve_light.svg" alt="Win rate by training steps: 34.7% at 365 million, 64.5% at 551 million, 81.0% at 1,290 million" width="860"></picture>

*Win rate without a key card during training, on 4,800 seeds that were used to compare models. The points up to 765 million steps were measured before the engine corrections described [below](#comparison-with-the-steam-version).*

### Key cards

Any of 82 Ironclad cards can be the key card. Two of them, Corruption and Break, never appear in rewards or shops; they only come from relics that an Ancient offers. The [deck guide](docs/DECKS.md) covers six common decks:

| Key card | Game plan | Card with the highest synergy | Score | Win rate of these decks without → with that card |
|---|---|---|---|---|
| [Dominate](docs/DECKS.md#dominate) | Stack Vulnerable, then turn it into Strength | Conflagration | +3.0 | 60% → 61% |
| [Barricade](docs/DECKS.md#barricade) | Keep adding Block that no longer expires | Cascade | +2.6 | 67% → 71% |
| [Feel No Pain](docs/DECKS.md#feel-no-pain) | Gain Block by exhausting cards | Stoke | +6.9 | 59% → 70% |
| [Demon Form](docs/DECKS.md#demon-form) | Survive while Strength grows every turn | Unmovable | +2.4 | 65% → 72% |
| [Rupture](docs/DECKS.md#rupture) | Gain Strength from losing HP | Crimson Mantle | +8.4 | 56% → 69% |
| [Perfected Strike](docs/DECKS.md#perfected-strike) | High damage early, a moderate number of Strikes | Hellraiser | +5.7 | 58% → 61% |

The synergy score is the win rate a card adds to this deck minus what it adds to other decks, in percentage points. It separates cards that fit a deck from cards that are good everywhere. The scores come from 1,178,000 training runs that reached the bosses of Act 3.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/deck_dominate_dark.svg"><img src="docs/art/deck_dominate_light.svg" alt="Synergy scores of cards and relics in Dominate decks, and win rate by the number of Vulnerable cards" width="860"></picture>

These win rates cannot be compared with those under [Results](#results). They come from training runs, in which the agent deliberately varied its moves, and from earlier, weaker versions of the network, and they count only runs that reached the bosses of Act 3. The data is observational: the agent chose the cards itself, and a high score does not prove that a card caused the wins.

## How it works

The agent sees the game as a list: every card, enemy, relic, potion and map node is one entry. A transformer, the kind of network that is also used for language models, reads the list and scores each legal action, in combat and outside it. It has 11.5 million parameters. It first imitated recorded runs of human players and then learned by playing (PPO). About half of the training runs start from saved positions in front of bosses and elites and are then played to the end.

The agent only receives information that a player has. The order of the draw pile and the outcome of future rolls are hidden from it. The move patterns of the enemies are included, since players know them from experience.

### Search

`scripts/eval_search.py` adds search at decision time. It plays the most promising moves ahead in copies of the game in which all hidden information is shuffled again. On the same 1,200 seeds, search raised the win rate from 80.1% to 87.6%.

```bash
.venv/Scripts/python scripts/eval_search.py models/ironclad_a10.pt 600 output/search.json \
  --rooms Boss,Elite,Monster --k 3 --worlds 4 --tau 0.02
```

### Comparison with the Steam version

All results come from the game's own code, run without graphics. To check that this engine follows the same rules as the game, 37 complete runs (23,048 actions) were played in both at the same time, with a [mod](real_game/README.md) that repeats every action on the screens of the Steam version. Three errors in the engine were found and corrected. Since then, both are in the same state after every action of these runs: deck, piles, relics, enemies, map, rewards, shops and all random number generators. The runs came across all 62 events and 85 of the 87 encounters. See the [details](docs/GAME_BACKEND.md#side-by-side-with-the-steam-version-12-29) and [other checks](docs/GAME_BACKEND.md#audits-of-all-events-encounters-and-cards).

## Evaluation and training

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

Repeating the evaluation can change the result of a few runs, because rounding depends on which runs the GPU processes together. In one check, one of the 4,800 runs ended differently. The last command prints the win rate for each card. With a different list of cards, each card gets other seeds, so its result changes.

These commands use the seeds on which models were compared during development. The win rate there is 81.0% without a key card and 79.5% with one. The seeds of the table under [Results](#results) are played with `--conds none,own --cards all --seeds 0:4800 --per-card 600 --base 2000000`, which takes about an hour.

Both evaluations run 44 copies of the engine at once. If memory is short, use fewer with `EVAL_GPU=16` in front of the first command and `--engines 16` for the key cards.

### Training

```bash
scripts/train.sh runs/mine 25e6 --init models/ironclad_a10.pt
```

This continues from the published model for 25 million steps, which takes about an hour on a Ryzen 9 7950X with an RTX 4080 SUPER and 32 GB of memory. Add `--envs 32` if memory runs out. The training settings of the published model changed several times along the way, so a single command does not reproduce it from scratch. [ENTITY_PIPELINE.md](docs/ENTITY_PIPELINE.md#the-published-network) lists the settings of each stage.

## Repository layout

| Path | Content |
|---|---|
| `models/` | Trained model |
| `scripts/` | Start with `review.py`, `habits.py`, `battle_log.py`, `eval_rules.py`, `eval_promise.py` and `train.sh`. The others are tools for experiments and checks. |
| `examples/` | Record of a run and its review |
| `sts2_env/game/` | Engine client, environment, network and search |
| `patches/` | Changes to sts2-cli |
| `configs/` | Reward settings |
| `real_game/` | Mod that plays the agent's runs in the Steam version for the comparison |
| `results/` | Results of the evaluations |
| `tests/` | Tests. Many belong to the earlier Python simulator. |
| `docs/TUTOR.md` | How a run is reviewed, and how this was checked |
| `docs/DECKS.md` | Deck guide with synergy scores |
| `docs/REPORT.md` | Training notes: what helped and what did not |
| `docs/ENTITY_PIPELINE.md` | Observations, network and training |
| `docs/GAME_BACKEND.md` | The engine and how it was checked against the game |
| `docs/EXPERIMENTS.md` | Log of all experiments |
| `docs/video/` | Recording of a run in the Steam version |
| `bridge_mod/`, `docs/legacy/`, the other folders in `sts2_env/` | Earlier Python simulator of the game, not needed for the tutor |

## License

This repository has no license file, because [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), the project it is based on, has none. The changes in `patches/` apply to sts2-cli, which is under the MIT License ([notice](patches/LICENSE)). AlphaDefect-Public is under the MIT License too, and the font in the drawings is under the SIL Open Font License.

## Acknowledgements

- [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), the project this repository is based on
- [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT), the headless engine
- [hmty-CHEN/AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public) (MIT), whose approach is used to read the move patterns of enemies
- [Spire Codex](https://spire-codex.com), the source of the human runs used for the first imitation learning
- [Nanum Pen Script](https://fonts.google.com/specimen/Nanum+Pen+Script) (SIL OFL), the font in the drawings
- Claude, which assisted with code, documentation and drawings

## Disclaimer

This is an unofficial fan project and is not affiliated with Mega Crit. Slay the Spire 2 belongs to Mega Crit. The repository contains no game files, no decompiled game code and no replays of other players; a copy of the game is required.
