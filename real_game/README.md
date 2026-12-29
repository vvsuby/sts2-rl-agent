# Real game check

The agent is trained and tested in a headless engine. This folder holds the check of that engine against Slay the Spire 2 itself.

`scripts/real_game.py` plays the same run on both sides at the same time. The agent decides from the state of the engine. Every action is also carried out in the game, by a small mod that presses the buttons of the game's own screens. After each action the complete states of both sides are compared. The first difference ends the run and is written to a file.

## Setup

The mod is for version 0.115.0 of the game. It is built against the installed game and needs nothing else. If the game is not in the default Steam folder, set `STS2_GAME_DIR` to its location first.

```bash
game=${STS2_GAME_DIR:-"C:/Program Files (x86)/Steam/steamapps/common/Slay the Spire 2"}
dotnet build real_game/RealGame.csproj -c Release -o output/real_game_mod
mkdir -p "$game/mods/real_game"
cp output/real_game_mod/real_game.dll output/real_game_mod/real_game.json "$game/mods/real_game/"
```

The engine comes from `scripts/setup_sts2_cli.sh`, as for everything else in this repository.

## Use

```bash
source env.sh
.venv/Scripts/python scripts/real_game.py --launch --seeds 1000003 1000005
```

The script starts the game, plays the seeds one after another (about three minutes each) and closes the game again. The mouse and the keyboard are not used, but clicks into the window can disturb a run.

| Option | Meaning |
|---|---|
| `--seeds SEED[:CARD] ...` | Seeds to play, each with a key card if one is named, for example `1002160:RUPTURE`. |
| `--pace SECONDS` | For watching: normal animations instead of the fastest ones, and a pause before every action (half as long in combat) with a caption that names the action and its probability. Two equal cards are two actions, and the caption gives the probability of one. |
| `--game-args="..."` | More arguments for the game, for example `--game-args="--gpu-index 1"`. The game can record itself: `--write-movie C:/run.avi --fixed-fps 30`. With `--pace`, the folder of the seed then gets `captions.txt`: the frame of the film, the floor and the text of every caption. The recording in `docs/video/` was made with `--pace 2` and `--fixed-fps 15`. |
| `--fake` | A second engine in the place of the game, to test the script. |

The game runs without Steam and with a data folder of its own in `output/real_game/appdata`. The saves, settings, achievements and other mods of the installed game are neither used nor changed.

## What is compared

- Player: HP, gold, deck and all piles in order with upgrades and enchantments, relics and potions with their counters
- Combat: enemies, HP, Block, powers, the next move of each enemy
- Run: map, position, coming events and encounters, the state of every random number generator
- What is on offer: card rewards, goods and prices in shops, options of events and rest sites, cards of a selection

Clocks, ids and statistics are left out. The list is at the top of `Fingerprint.cs`, which is compiled into both sides. A run ends with the rewards of the last boss.

`output/real_game/runs.jsonl` gets one line per run. After a difference, the folder of the seed holds both states and the lines that differ, together with the last actions.

## Removing the mod

Delete the folder `mods/real_game` in the game's folder. In a normal start the mod does nothing, but while it is there the game counts as modded and keeps its saves in a separate place.
