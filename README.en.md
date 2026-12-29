<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_title_dark.svg"><img src="docs/art/en_title_light.svg" alt="Pick just one card. I will try to win with it." width="860"></picture>
</p>
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_card_dominate_dark.svg"><img src="docs/art/en_card_dominate_light.svg" alt="Dominate" width="128"></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_card_barricade_dark.svg"><img src="docs/art/en_card_barricade_light.svg" alt="Barricade" width="128"></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_card_feel_no_pain_dark.svg"><img src="docs/art/en_card_feel_no_pain_light.svg" alt="Feel No Pain" width="128"></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_card_demon_form_dark.svg"><img src="docs/art/en_card_demon_form_light.svg" alt="Demon Form" width="128"></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_card_rupture_dark.svg"><img src="docs/art/en_card_rupture_light.svg" alt="Rupture" width="128"></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_card_perfected_strike_dark.svg"><img src="docs/art/en_card_perfected_strike_light.svg" alt="Perfected Strike" width="128"></picture>
</p>

# sts2-rl-agent

An AI that plays whole runs of Slay the Spire 2: Ironclad, Ascension 10, all three acts. [한국어](README.md)

You may name one card before the run starts. The agent then tries to get that card and to use it. The card is never given for free. It has to turn up in a reward or a shop, and the agent decides when it is worth taking.

The goal is a deck built around that card. So far the agent gets it and plays it; collecting the cards that go well with it comes next, and measuring which ones do was the first step. The trained network is not published, which means you cannot ask it for a run here.

## What goes with what

| Key card | Works best with | Synergy | Win rate (without it → with it) |
|---|---|---|---|
| Dominate | Offering | +2.8 | 49% → 54% |
| Barricade | Cascade | +3.8 | 58% → 64% |
| Feel No Pain | Stoke | +7.9 | 49% → 61% |
| Demon Form | Unmovable | +3.6 | 56% → 64% |
| Rupture | Crimson Mantle | +10.4 | 45% → 61% |
| Perfected Strike | Hellraiser | +7.5 | 48% → 52% |

Synergy is how much a card adds to this deck beyond what it adds to any other deck, in points of win rate. It comes from 434,000 practice runs that reached the last two bosses. Practice runs make some moves at random on purpose, so these win rates are lower than the agent's real strength and should only be compared with each other. The cards were picked by the agent itself, so this is an observation and not an experiment. More combinations, relics to avoid and example decks are in the [deck guide](docs/DECKS.md) (Korean); the calculation is in [scripts/synergy.py](scripts/synergy.py).

## How strong it is

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/en_curve_dark.svg"><img src="docs/art/en_curve_light.svg" alt="Win rate by decisions learned from: 34.7% at 365 million, 49.3% at 440 million, 67.6% at 615 million" width="860"></picture>

On 29 December 2026 the network won 3,245 of a fixed set of 4,800 runs, 67.6%, on game version 0.115.0 and without a named card. Looking ahead before each move helps a lot: the network of 440 million decisions won 48.2% of 600 runs alone and 63.7% with look-ahead. The newest network has not been measured that way yet.

For comparison, human players on [Spire Codex](https://spire-codex.com/stats) win 14.3% of their Ironclad runs at Ascension 10. Among published agents, [AlphaDefect](https://arxiv.org/abs/2611.31076) reports 67.9% with the Ironclad (73.1% with search) and [SpireNet](https://arxiv.org/abs/2612.14299) 91.9%, each on a slightly older version of the game.

Training runs on one PC (Ryzen 9 7950X, RTX 4080 SUPER) and should end on 30 December. The final numbers will come from runs that were never used before.

## How it works

The rules are not re-implemented. The game's own code runs without its graphics through [sts2-cli](https://github.com/wuhao21/sts2-cli). Every card, enemy, relic, potion and map node becomes one token, a transformer with 11.5 million parameters reads them, and every legal move gets a score. It learns with PPO, partly from whole runs and partly from saved fights against bosses and elites.

The network sees what a player could see on screen or know from experience, including the usual move patterns of each enemy. It does not see the order of the draw pile or how the next roll will fall. Look-ahead plays a few moves in copies of the game in which everything hidden has been shuffled again.

Details: [entity pipeline](docs/ENTITY_PIPELINE.md), [game engine](docs/GAME_BACKEND.md), [all experiments](docs/EXPERIMENTS.md), [how the named cards will be tested](docs/PROMISE_TEST.md).

## Running it

Windows with Git Bash, Slay the Spire 2 v0.115.0 from Steam, Python 3.12, a .NET 9 or newer SDK, and an NVIDIA GPU for training.

```bash
git clone https://github.com/vvsuby/sts2-rl-agent && cd sts2-rl-agent
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python -m pip install -e . --no-deps
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh   # builds the engine and prints the variables to set
export STS2_CLI_DIR=...  STS2_DOTNET=...  PYTHONUTF8=1
.venv/Scripts/python -m pytest -q tests/test_game_backend.py tests/test_entity_policy.py
```

Game files, decompiled game code, other players' replays and trained weights are not in this repository. Work from before December 2026, on a simulator written in Python, is kept in [docs/legacy](docs/legacy/SIMULATOR_README.md).

## Credits

- [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), where this repository started. It has no licence file.
- [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT), the engine without graphics.
- [hmty-CHEN/AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public) (MIT), for the way it reads enemy move patterns.
- [Spire Codex](https://spire-codex.com), source of the human replays used for the very first training. They are not redistributed.
- The handwriting is [Nanum Pen Script](https://fonts.google.com/specimen/Nanum+Pen+Script) (SIL OFL).
- Code, text and drawings were made with help from Claude.

Slay the Spire 2 belongs to Mega Crit. This is a fan project for research and study and has no connection to them.
