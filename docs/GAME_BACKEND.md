# Game backend (sts2-cli)

`STS2GameEnv` (`sts2_env/game/`) runs the full-run environment on the real
game code instead of the Python simulator. It drives
[sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT, by wuhao21), which runs
Slay the Spire 2's own `sts2.dll` headless and talks JSON over stdin/stdout.
sts2-cli is an external dependency: nothing of the game is copied into this
repository, and of sts2-cli only patches against it (`patches/`; sts2-cli is
MIT, by wuhao21).

The env exposes the same observation `Dict` (built by
`_build_observation_space` from the same `include_*` flags), the same
`Discrete(157)` action space laid out by `_LAYOUT`, `action_masks()` and the
same info keys as `STS2RunEnv`, so checkpoints and scripts work with either
backend.

## Install

Needs Slay the Spire 2 installed through Steam (sts2-cli copies its DLLs), a
.NET 9+ SDK and Python.

```bash
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh [dest_dir] [game_dir]
```

It clones sts2-cli next to this repo, checks out fec723a, applies the patches
it lists from `patches/`, runs sts2-cli's `setup.sh` (copies the game DLLs into
lib/, patches them, builds), makes a Release build, installs the .NET 9.0.7
runtime and writes `env.sh`, which sets `STS2_CLI_DIR`, `STS2_DOTNET` and the
settings the results were measured with: `source env.sh` in every new shell.
On Windows run it from Git Bash. The client starts
`dotnet <STS2_CLI_DIR>/src/Sts2Headless/bin/<config>/<tfm>/Sts2Headless.dll`
directly (not `dotnet run`), with `$STS2_DOTNET` when set. The build targets
net9.0; on a machine that only has a newer runtime (e.g. .NET 10) the client
sets `DOTNET_ROLL_FORWARD=Major`, but there the game's Harmony patches fail
silently and runs differ, so point `STS2_DOTNET` at the 9.0.7 runtime.

## Use

```python
from sts2_env.game.env import STS2GameEnv

env = STS2GameEnv(character_id="Silent", ascension_level=0, max_acts=1,
                  reward_shaping=True, include_deck_features=True)
obs, info = env.reset(seed=0)          # same seed -> same run
obs, reward, terminated, truncated, info = env.step(int(env.action_masks().argmax()))
env.close()
```

```bash
python scripts/train_full_run.py --backend game --n-envs 4 --max-acts 1
python scripts/evaluate_model.py output/run/final_model.zip --backend game
STS2_CLI_DIR=... python -m pytest tests/test_game_backend.py
```

`--backend sim` is the default everywhere. `train_full_run.py` runs a random
baseline before training and an evaluation after it (50 and 100 episodes by
default; `--baseline-episodes 0` / `--final-eval-episodes 0` skip them).
`collect_bc_dataset.py --backend game` collects with the JSON bot (see
[Heuristic bot](#heuristic-bot)). `bc_pretrain.py` needs no flag (same spaces).

Constructor arguments are `STS2RunEnv`'s plus `cli_dir` (default
`$STS2_CLI_DIR`) and `response_timeout` (seconds per engine reply, default 30).
`boss_practice_mode=True` and `enable_neow=False` raise `ValueError`: the game
always starts with Neow and cannot spawn a boss directly.

## How it runs

- One engine process serves one run: a second `start_run` in the same process
  fails with `State is already set`, so every `reset()` starts a fresh
  process, and the process is closed when the episode ends.
- Engine failures (process exit, no reply within `response_timeout`,
  `error_code: combat_turn_timeout`, or an action rejected twice) end the
  episode with `truncated=True`, reward 0 and `info["engine_error"]`.
- An action that maps to nothing, or that the engine rejects once, is replaced
  by a safe default (end turn, leave the room, first option, ...);
  `info["fallback"]` names the reason for that step.
- Decisions the agent has no say in (`unknown`) are answered with `proceed`
  inside `step()`.
- At episode end `info["backend_stats"]` counts fallbacks, auto-proceeds and
  offers that did not fit the layout, and `info["unmapped_names"]` lists the
  names the encoder could not map.

### What the patch changes in sts2-cli

- **The game's own GodotSharp.dll** instead of sts2-cli's Godot stubs (setup.sh copies it).
  The stubs lacked members the game calls (`Node.GetPath`, `Vector2I.One`, ...), so any game
  method that used one failed to compile, and Harmony could not patch it either.
  `GodotShim.cs` stands in for the Godot runtime: every native call goes to a trap that prints
  the stack and exits 97, and the few Godot statics game logic uses (log, command line, clock,
  files, main loop, deferred calls) get headless replacements.
- **`HeadlessUi.cs`**: game logic that reaches into UI nodes without a null check (screen shake
  in Amalgamator, debug audio in Dense Vegetation, the event layout in Trial, ...) gets empty
  UI singletons, and every UI-namespace method that non-UI game code calls does nothing and
  returns an empty value. The list of those methods is scanned from sts2.dll once and kept in
  `bin/.../ui_callees.<module id>.txt`. Trial's portrait effect is skipped.
- **Crystal Sphere** is a decision: `crystal_sphere` with `grid` (rows of `#` hidden, `.`
  uncovered and empty, `R P C X G` the item kind uncovered there) and `divinations_left`;
  `crystal_sphere_click {x, y, tool}` digs.
- **Rest site**: a card reward that resting raises (Dream Catcher) is waited for and shown;
  before, the option timed out after 3.75 s and returned the same rest site, and a greedy
  policy repeated it until the step limit.
- **Many runs per process**: `start_run` and `load_save` first clear the previous run the way the
  game does on returning to the main menu (`RunManager.CleanUp`), then this simulator's own
  per-run state. `STS2GameEnv(reuse_engine=True)` (`train_entity.py --reuse-engine`) uses it and
  skips ~1 s of process start per run. 2026-12-10: dev 100 greedy gives the same floor on every
  seed as fresh processes; six whole runs step for step identical.
- **Enemy move forecast**: each enemy carries `move_id` (the move it shows) and `next_moves`,
  the monster's state machine walked without reading a random stream: fixed follow-ups with
  `prob` 1 up to three turns ahead, and at a roll every move it can land on with its `prob`
  (docs/ENTITY_PIPELINE.md). Until 2026-12-18 this was a roll-ahead on a copy of the game's RNG.
  Known gap (2026-12-28): the act-1 fight with Two-Tailed Rats. Their call for help is allowed by a count of the rat's own
  moves that changes while the forecast stands still, so `next_moves` does not list a rat's first call (72 of 74 calls in 40
  fights). The other enemies whose rolls have such rules were read in the game's code: their forecasts are complete.
- **Ascension 10's second final boss** is fought (2026-12-16; sts2-cli reported victory after the
  first), and the act choice hashes the seed as the game does. `write_continue_save` /
  `load_save` keep and restore the game's own save (boss restarts).
- `enter_room`, `set_player`, the `fallen` list of dead enemies that come back, stack traces
  in error replies.
- **Waiting** (2026-12-18). The simulator waits for the game's background work in loops of
  `Thread.Sleep`, and on Windows a `Sleep(1)` lasts a 15.6 ms timer tick. Over five whole runs
  played by the policy the engine answered 2,199 requests in 51.5 s; after the changes below the
  same 2,199 requests take 8.5 s, and the 60-run audit (`scripts/audit_actions.py`) gives the same
  numbers as before, decision for decision.
  - The wait added on 12-16 for a kill that is still resolving (Feed) looked at "no enemy alive"
    and ran all 200 rounds, 3.1 s, after every card played while fallen enemies waited to
    revive: 74% of that time. It asks `CombatManager.IsEnding` now, the game's own test.
  - `timeBeginPeriod(1)` at start: sleeps last what they say.
  - A rest-site option or a shop purchase that a card selection pauses is tracked
    (`_pendingOptionTask`) and waited for when the selection is answered, instead of 200 ms;
    the polls of 10 ms while such a task runs are 1 ms.
  - What a card becomes after an upgrade is computed once per card id, level and keywords,
    not by cloning every card of deck and hand at every export.
- The engine process still grows with play, about 10 MB per run (12-18; not the upgrade
  preview: the cache left it unchanged), so `STS2GameEnv.REUSE_MAX_RUNS` starts a fresh process
  every 12 runs (1.2 s; a reused process starts a run in 0.04 s).

### A faster copy (12-22)

`patches/sts2-cli-fast.patch`, applied to a second copy of the patched engine and built with
`-c Release`, gives the same answers at a fraction of the cost: 12,921 recorded commands (20 runs
and 40 boss starts at Ascension 10) differ in nothing but line numbers inside one error's stack
trace. A quarter of the engine's time was the game asking all 60-100 models in play, for every card
of every answer, whether they change its cost, keywords or damage; now only the types that can are
asked (`FastHooks.cs`). The export and the JSON took more than half of the rest.

| CPU per command | engine as before | fast copy |
|---|---|---|
| first 20 runs of a process | 3.1 ms | 1.8 ms |
| after 60 runs | 1.4 ms, 399 MB | 0.6 ms, 111 MB |

Since 12-23 (warm process, two engines side by side with the 12-22 copy) it takes 0.36 ms instead of
0.69: the walks over all listeners leave out models without any hook, the map's path pruning makes
each piece of path once, and the text of a card or relic is kept until the card changes. The client
sets `STS2_DELTA=1`: deck, relics and piles come as `0` when they are the same as last time (58% of
an answer was the deck, 93% of the time unchanged) and `GameClient._fill` puts the last ones back.

The fast copy does not grow with play, so one process can serve many runs and keep the code .NET
has compiled well. Train with `STS2_CLI_DIR=<the copy> STS2_LEAN=1 STS2_REUSE_RUNS=500`:
`STS2_LEAN` leaves out rules texts the agent does not read. It holds `sts2-cli-priv.patch` as well.

Since 12-24 (`patches/sts2-cli-tokens.patch`, on top of the fast and the search patch) the engine can make a
fight's observation itself: with `STS2_TOKENS=1` the numbers of `entities.encode_entities` come as bytes behind
the JSON line, and what only they need is left out of the JSON. `scripts/check_tokens.py` compares them with
Python's, number for number; scripts that read the fight's state (audits, search) run without the variable.

Also since 12-24 (`patches/sts2-cli-replay.patch`, on top of the tokens patch) the state says how often a card of the hand would
be carried out (`stats.replays` = the extra times; the damage rows count them) and how many cards on top of the draw pile the
player has seen put there, in their order (`known_top`). `scripts/check_replay.py` plays every Ironclad card once and twice and
compares what was announced with what happened: 172 plays, 7 cards announce a little too little when carried out twice because
their first time changes the second (Bash, Break, Fight Me, Rampage, Setup Strike, Thunderclap, Uppercut), all others right.

### Audits of all events, encounters and cards

`scripts/audit_events.py` presses every unlocked option of every event, and
`scripts/audit_encounters.py` fights every encounter at 999 HP; both report errors with the
game frame that threw. 2026-12-10: 107 / 107 options and 88 / 88 encounters run (one of them is in no act's list, so that 87 can come up in a run; before the
GodotSharp switch: 98 / 107).

### Rules that live in the game's screens (12-24, 12-28)

The game's library decides what a choice does, but some limits and some choices exist only in the code of its screens, which a
headless engine never runs. Until 12-24 the engine therefore played by easier rules, and every win rate up to 365M decisions is
too high (the same network: 45.5% then, 41.0% with these rules). `patches/sts2-cli-rules.patch` puts them into the host:

| Screen | The game | Before |
|---|---|---|
| Shop | removes one card a visit | any number at the same price |
| Knowledge Demon's curse (also Toolbox, Abundance) | one card must be taken | could be skipped |
| Map | an act starts at its Ancient | could be passed |
| Battleworn Dummy | pays through its event only | paid like a fight as well |
| Winged Boots | three free steps on the map | did nothing |
| Potion reward, belt full (12-28) | leave it, or throw a potion away (or drink it) and take it: decision `potion_reward` | the potion was lost |
| Fake Merchant (12-28) | six relics at about 50 gold: decision `shop` | the event was passed over |
| Card reward (12-28) | Driftwood's REROLL, Pael's Wing's SACRIFICE: `other_options` | both relics did nothing |
| Card selection (12-28, v0.115.0 only) | the line over the cards says what they are for (to exhaust, to discard, to remove ...): `prompt` | the cards alone, and a guess from the event's text (`env.PROMPTS`, `entities.GIVES_UP`) |

`scripts/check_screens.py` presses each of them on the engine (a minute). Still missing, all of them things a player may do and the
agent cannot: potions outside fights, a Foul Potion for a merchant, leaving a relic or a special card of a chest or an elite.

`patches/sts2-cli-v115.patch` carries the host over to game v0.115.0 (the names the network knows are kept where v0.115 only
renamed a move or a number). The runs of the two versions are different runs for the same seed: compare sets of seeds only.

`patches/sts2-cli-memory.patch` (12-28, engine `sts2-cli-115e`) tells what a player sees or remembers and the engine did not say. The
network has no memory: what it is not told now it does not know.

| What | How it is told | Whom it concerns |
|---|---|---|
| the gold rim of a card in hand: its condition is met | `golden` in the card's stats | Evil Eye (blocks twice once a card was exhausted this turn), Forgotten Ritual |
| what Mad Science (event Tinker Time) became | only the numbers of its type and its rider; before, those of all nine cards it could be | 12% of the final decks |
| a relic without a sign on its icon has done its work for this turn or fight | `used` | Music Box, Permafrost, Ruined Helmet, Centennial Puzzle, Lava Lamp, Demon Tongue |
| Attacks played this turn; block given this turn | `shown` of the powers Juggling and Skittish | |
| the HP that Crimson Mantle and Inferno take at the start of each turn: it grows with each copy played | `costs` of the power | Crimson Mantle is in 25% of the final decks |
| the HP that can still be lost this turn | the counter of Beating Remnant (at most 20 a turn) | |
| the rooms that Fur Coat marks (every enemy there has 1 HP) | `marked` in `get_map`; per route the fewest and the most (`route_summary`) | |
| what an event's option names: the relic to give and the one to get, the card the bridge takes, the potion a visitor wants ... | `names` of the option: the ids in its hover tips, a card of the deck as its place there; the choice points at that token (`NAMED` in `entities.py`) | Relic Trader, Slippery Bridge, The Future of Potions, Ranwid, Museum of Torture, Stone of All Time, Wongo's, Thermae Nonupeipe |
| the type of the cards a potion is traded for (The Future of Potions) | `gives` of the option | |
| the three cards of each bundle of Scroll Boxes | `id`, `upgraded`, `after_upgrade` of the cards; before, one hash for each triple | offered at the start of 13.5% of the runs |
| the price of the shop's card removal | `card_removal_cost` was sent, `entities.py` did not read it | every shop |

The forecast of the HP lost when the turn ends (`_forecast` in `entities.py`, `Forecast` in `Tokens.cs`) knows these two since then, and
Wuppy, who takes every attack before the block does: right for 88.1% of 3,451 turns before, 96.2% now. Left out: Tungsten Rod (1 HP
less for every hit), Stampede (random), HP gained by Regen, enemies that die by Thorns during their attack. A card that wins the fight
(no living enemy but minions, and none that comes back or leaves others behind: `LASTING`) costs only what it takes itself, for no turn
ends after it: said of 428 cards in 24 runs, true of all 428. Corruption counts as Exhaust on every Skill (Feel No Pain).

Checked field by field on 147 states (12-28): each value the engine sends was changed, one at a time, and the network's input compared.
What still changes nothing on purpose: names and texts (the ids are read), the price of a sold-out shelf, `min_select` / `max_select` of a
card selection, the changed numbers of single cards inside the piles.

`env.py` asks for the map again when Golden Compass or Fur Coat is taken: they change the map of the act they are found in, and the
network saw the routes of the old one for all of act 2.

### Side by side with the Steam version (12-29)

The rules above were found by reading. `scripts/real_game.py` checks them on the game itself: it plays a run in the engine and sends
every command to the installed game as well, where the mod in `real_game/` presses the game's own buttons. After each command both
sides write down their state as text and the script compares the lines: about 630 at the start of a run, up to 900 in a fight. Among
them are the run as the game would save it, every random number generator with its inner state, all piles in their order, the next
moves of the enemies and whatever is on offer. [real_game/README.md](../real_game/README.md) says what is left out. The engine answers
to the command `fingerprint` for this (`patches/sts2-cli-fingerprint.patch`).

| Runs of the agent, best move each time | Won | Actions | Differences |
|---|---|---|---|
| seeds 1000000 to 1000013 | 11 of 14 | 8,146 | 1, corrected |
| six won runs with the six key cards of the [deck guide](DECKS.md) | 6 of 6 | 4,254 | 0 |
| seven more: a first trial (seed 5000777) and six for rare relics | 5 of 7 | 4,397 | 1, corrected |
| ten for the events and encounters that were still missing (12-30) | 9 of 10 | 6,251 | 1, corrected |

The first difference was the order of a choice inside an effect. In run 1000008, at the 330th action, Gambling Chip asks which cards to
replace. In the game the energy of Very Hot Cocoa has already come by then (7), in the engine it had not (3). The game sets an effect
that asks the player aside, carries out the rest of that moment and then asks, but it skips this for the kind of card selector that a
headless host installs. This concerns every choice inside an effect that is not a card the player plays: Gambling Chip, Toasty
Mittens, Choices Paradox and Toolbox, and cards that Hellraiser or Stampede play. `patches/sts2-cli-order.patch` lets these effects
wait as in the game, and `scripts/check_screens.py` has a rule for it. The run was played again, to the end and without a difference.
Two of the recorded human runs had stopped for the same reason; with the same change in the engine of their version, v0.111.1, both
can be replayed to the end.

The second difference was first found by reading. The host takes the cards of a reward itself, and in the game a reward listens for new
relics until its card is taken, because Wing Charm puts an enchantment on a card of an open reward. In the engine the rewards of all
earlier fights went on listening, and buying Wing Charm drew one more random number for each of them. In run 1002296 with Corruption
as the key card the relic is bought on floor 39, after 17 cards were taken. There the two sides went apart, at the 472nd action: the
dice of the rewards had been rolled 282 times in the engine and 265 times in the game. `patches/sts2-cli-rewards.patch` ends a reward
when the game does, `scripts/check_screens.py` has a rule for it, and the run was played again to the end (618 actions) without a
difference. The odds of the rewards were right before, and only 7 of the 3,900 runs with a key card end differently through it.

The engine with both corrections was then put beside the versions that the earlier runs had been compared with. It gives the same state
after every action of these 27 runs.

The third difference came up in the ten runs of 12-30: in run 1004776, at the 486th action. The agent wins the fight of the event
Battleworn Dummy there, the prize is a potion, and both potion slots are taken. The game asks at once which potion to give up. The
engine went on to the map and asked only after the next room had been chosen, because this event pays when its fight is left and not
with the rewards of the fight. `patches/sts2-cli-rewards.patch` now asks before the map, `scripts/check_screens.py` has a rule for it,
and the run was played again to the end (757 actions) without a difference. The other 36 runs were played in the engine with and
without this correction, and the state is the same after every action. So are the choices and the end of 123 runs played both ways.

Three runs stopped at first at the event Doll Room, whose options the game names by the printed title of a relic and the engine by the
title's key. The comparison uses the key there; no rule was involved.

The order in which a run meets its events and encounters is fixed when it starts. For the last ten runs this order was read from the
engine for about 51,000 seeds and 96 of them were played in the engine alone. The ten chosen from these had together every missing
event and all but two of the missing encounters. They were played by the network at 1,065M decisions, the first 27 by the one at 640M.

The 37 runs came across all 62 events, all 8 Ancients and 85 of the 87 encounters. The agent played 152 different cards (14,594
times), held 193 different relics and used 50 different potions. A rule that did not come up in these runs is not checked by them,
nor is anything the agent cannot do. The runs say little about the win rate: there are few of them, and most were not chosen at
random.

Not met: the strongest of the three Battleworn Dummies, and the fight with the Fake Merchant, which only starts when a Foul Potion is
thrown at it.

Known from reading only: for Gnarled Hammer and Kifuda the engine also accepts a choice of no card, the game asks
for one at least. Rolling Boulder hits several enemies at once, in the game one after the other from left to right. The choice of a
card to upgrade at a rest site or to remove in a shop can be left again in the game, not in the engine.

## Action mapping

| Decision | Slots | Sends |
|---|---|---|
| `combat_play` | 0 end turn, 1-10 card, 11-60 card x target, 61-114 potion x target | `end_turn`, `play_card`, `use_potion` |
| `card_select` (any phase) | 0 confirm / skip, 1+i card i | `select_cards`, `skip_select` |
| `map_select` | 115-119 | `select_map_node` for choices 0-4 |
| `card_reward` | 120-122 pick 0-2, 123 skip, 124-126 pick 3-5 | `select_card_reward`, `skip_card_reward` |
| `card_reward`, `other_options` | 399+ | `card_reward_option` REROLL / SACRIFICE (token policy only) |
| `potion_reward` | 123 leave, 399+i for potion i | `skip_potion`, `take_potion` (token policy only) |
| `bundle_select` | 120-122 | `select_bundle` |
| `shop` | 130 leave, 131-139 | `leave_room`, `buy_card` / `buy_relic` / `buy_potion` / `remove_card` |
| `rest_site` | 140-144 | `choose_option` on enabled options |
| `event_choice` | 145-148 | `choose_option` on unlocked options |
| `crystal_sphere` | 157 + (y*11+x)*2 + tool | `crystal_sphere_click` x, y, tool big / small on a hidden cell |

- Targets: the JSON lists only living enemies, and `target_index j` is the
  j-th of them, so enemy slot j in the observation is that same enemy.
- `card_select` with `max_select > 1`: slots 1+i toggle a local selection;
  slot 0 sends it once `min_select` is met. Single selects send at once.
- Shop: slots 131-139 are the first nine stocked, affordable items in the
  order cards, relics, potions, card removal. A purchase that leaves gold
  unchanged (e.g. potion slots full) is masked for the rest of that visit.
- Potions the simulator marks `AUTOMATIC` (e.g. Fairy in a Bottle) are never
  unmasked; potions are only used in combat, as in the simulator.
- Never unmasked: boss relic 127-129 (sts2-cli has no boss relic choice),
  treasure 149 (sts2-cli takes the first treasure relic itself), card reward
  reroll 149, player select 150-156, `discard_potion`.

## Observation slots the JSON cannot fill

Always zero on this backend:

- `hand_card_features[:, 3]` upgraded: hand cards carry no upgrade flag in
  `combat_play` (deck and card_select entries do).
- `hand_card_features[:, 12]` X-cost flag.
- `pile_summary[2]` exhaust pile size (only draw and discard counts are sent;
  `[3:6]` are zero on the simulator too).
- `pile_contents` (whole slice): only pile counts are sent.
- `future_intents` (whole slice): not filled. The engine does send each enemy's
  `move_id` and `next_moves` (see docs/ENTITY_PIPELINE.md); only the token
  policy reads them.
- All combat slices while a `card_select` interrupts a combat (that JSON has
  no hand or enemies).
- `run_scalar` phase bits TREASURE and BOSS_RELIC (no such decisions).

Filled differently from the simulator:

- Enemy slots are packed with living enemies only; the simulator keeps dead
  enemies in place with `alive = 0`.
- Hand damage/block are the engine's current preview values (after Strength,
  Weak, Frail, ...); the simulator encodes base values. Intent damage is the
  engine's displayed per-hit damage. A multi-hit attack arrives as `Attack`
  with `hits > 1` and is encoded as MULTI_ATTACK, as on the simulator.
- `run_scalar[7:9]`: potion slot capacity is not sent; 3 is assumed.
- `run_scalar[1]` total floor is the sum of per-act floors as reported by the
  engine (the JSON gives the floor within the act).
- Relics, powers, potions and monsters arrive as English display names. They
  are mapped back to game ids through the game's own localization tables,
  read at run time from `$STS2_CLI_DIR/localization_eng` (with an "upper-case
  the name" fallback), then to our enums. Cards arrive as ids
  (`CARD.BLUR` -> `CardId.BLUR_CARD`; our enum adds `_CARD` where a card
  shares its name with a power, and calls Sloth `SLOTH_STATUS`). Anything
  unmapped is left out of the observation, counted, and warned about once.
- Monsters: the simulator has no monster enum (string `monster_id`s) and the
  observation has no monster-identity slot, so names are only resolved to game
  entries for the unmapped count.

## Reward

Terminal rewards match the simulator: +1 win, -1 death, -0.5 for reaching
`max_steps`; engine failures give 0 (see above). `reward_shaping` and
`heuristic_shaping` recompute the simulator's terms from the JSON: floor
progress, act clear, combat win (leaving a combat alive), enemy HP removed
(from the living-enemy list), kills in a low-damage step, pre-boss rest and
curse picks.

- `max_acts`: the run is won when the engine enters act `max_acts + 1`, i.e.
  after the boss card reward; with `end_on_act_clear` and `max_acts=1` it is
  won as soon as the boss combat ends.
- `max_combat_turns`: a combat whose round exceeds it is a loss.
- info: `is_over` is `terminated`, and `truncated_by_max_steps` is set on a
  `max_steps` truncation (the simulator turns that truncation into a run loss
  first, so it reports `is_over=True`, `truncated_by_max_steps=False`).
  Extra keys: `decision`, `fallback`, `engine_error`, `seed`.

## Heuristic bot

`GameHeuristicBot` (`sts2_env/game/bot.py`) computes the scoring rules of
`sts2_env/heuristic_bot.py` from the decision JSON. `select(env)` reads only
the env's current decision JSON and `action_masks()` (through
`env.unwrapped`) and always returns a masked index; ties go to the lowest
index, as in the simulator bot. `choose_action(state, mask)` is the same as a
pure function.

```python
from sts2_env.game.bot import GameHeuristicBot

bot = GameHeuristicBot()
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(bot.select(env))
    done = terminated or truncated
```

```bash
python scripts/bot_eval.py --backend game --episodes 50 --max-acts 1 --end-on-act-clear
python scripts/bot_eval.py --backend game --episodes 50 --max-acts 1 --end-on-act-clear --random
```

Ported as in the simulator bot: the combat card score in HP-equivalent points
(damage, kill bonus, applying Vulnerable, block against incoming damage,
powers by remaining turns, Anger / Bloodletting / Hemokinesis / Offering /
Not Yet, energy cost), end turn at 0.5, potions kept for hard fights (an enemy
with 60+ HP or 3+ enemies) and scored by type, card reward pick values and the
skip rule, map node scores by HP / gold / floor, rest heal vs smith, shop
priorities, and event option order with the Sapphire Seed case.

Read differently, because the JSON carries resolved numbers:

- Attack damage is the card's `damage_by_target` row for the target
  (Strength, Weak and the target's Vulnerable already applied; `repeat` and
  X-cost hits from the engine), not base damage + Strength x 1.5. An
  untargeted attack is scored against the most threatening enemy, as before.
- Applying Vulnerable is valued from the card's `vulnerablepower` stat on any
  attack; the simulator bot lists Bash, Uppercut and Thunderclap with fixed
  turn counts.
- Incoming damage is the displayed intent damage, which already includes the
  enemy's Strength and the player's Vulnerable (`AttackIntent.GetSingleDamage`
  runs `Hook.ModifyDamage` against the player); the simulator bot adds enemy
  Strength and the x1.5 itself.
- Block is the engine's preview (Dexterity and Frail applied).
- The map's pre-boss rule (`floor >= 14`) uses the floor within the act; the
  simulator bot uses the total floor (the same in act 1).
- Shop cards arrive by display name and are mapped to card ids through the
  localization tables for the strong-card check.
- Sapphire Seed is recognised by the option `text_key` prefix
  `SAPPHIRE_SEED` (not yet seen in a run).

Not ported:

- 1-step lookahead (`use_lookahead`): the simulator bot deep-copies its
  RunManager; nothing as cheap exists here (engine save/load was not tried).
  `--lookahead` is refused with `--backend game`.
- Potion and relic picks inside a card reward (`pick_potion`,
  `pick_relic_reward`): the game's `card_reward` holds cards only; the engine
  collects other rewards itself.
- Boss relic choice and treasure: no such decisions on this backend.

Added, where the simulator bot has no rule (it takes the lowest valid slot):

- `card_select` at a rest site (smith): upgrade the non-upgraded card with
  the best pick value; in a shop (removal): a curse or status first, then the
  lowest pick value. Elsewhere the lowest valid slot, as in the simulator
  (confirm / skip when allowed, else the first card). Multi-selects toggle
  cards, never un-toggle, until `min_select` is met, then confirm.
- `bundle_select`: the first bundle (both bots score bundles 0).

Pick values stay Ironclad-centric as in the simulator bot (Ironclad's
Strike / Defend are -50; other characters' basics get the default 12).

## BC data

```bash
python scripts/collect_bc_dataset.py --backend game --episodes 1500 --max-acts 1 \
    --end-on-act-clear --min-floor 12 --workers 6 --out output/bc_game_act1.npz
python scripts/bc_pretrain.py --dataset output/bc_game_act1.npz --epochs 5 --out output/bc_game.zip
```

Same file as the simulator collection (every observation slice,
`action_mask`, `action`, `episode_length`; per-episode files merged at the
end), and `--episodes`, `--min-floor`, `--only-wins`, `--end-on-act-clear`,
`--workers`, `--maxtasksperchild` mean the same. Every episode runs its own
engine process; `--workers` runs episodes in `multiprocessing` processes
(spawn on Windows). An episode whose engine does not start (two attempts) is
skipped and logged instead of aborting the collection.

## Parallel training

```bash
python scripts/train_full_run.py --backend game --n-envs 8 --max-acts 1 --end-on-act-clear \
    --reward-shaping --baseline-episodes 0 --final-eval-episodes 0
```

`--n-envs N` > 1 uses SB3's `SubprocVecEnv` (spawn on Windows) with one
engine process per env; closing it closes every engine. `SubprocVecEnv` steps
the envs in lockstep, so each reset (about 1 s, of which `start_run` is
0.8-0.9 s and the process start 0.09 s) holds up the whole batch. With short
(~70-step) episodes the rollout stayed between 41 and 56 steps/s for N = 1 to 8
(see below), while four bare envs in separate processes step at 169 steps/s.
Longer episodes raise that ceiling; overlapping resets would need each env to
prepare its next run ahead of time.

## Names our enums do not have

Checked by resolving every title in the `localization_eng` tables of the
sts2-cli fec723a build used here (2026-12-07); `MOCK_*` entries are the
game's test content. These are simulator gaps, not mapping bugs.

- Cards, 38 of 624 (+6 MOCK): BLADE_SYMPHONY, BLAZE, CACOPHONY, CHRYSALIS, CONCOCT,
  CONSTELLATION, DESPAIR, FADE, FLAME_IN_THE_DARK, GHOST_EATER,
  GOOD_INSTINCTS, HIBERNATE, IMITATION_LEARNING, IMMORTALITY, IMPALE,
  MIDNIGHT, OFF_BY_ONE, ONE_FOR_ALL, OUTRAGE, PAELS_STRIKE, PITY, PLOT,
  QUICK_SLASH, RESERVES, SHARP_EDGE, SOULBOUND, SPIKED, STAR_BLAST,
  STAR_SHIELD, SWIFT_STRIKE, TEZCATARAS_MIGHT, THE_BALL, TRAINING_STRIKE,
  TUTOR, UNDERWORLD, VETERAN, VISIONS_OF_GRANDEUR, WARP_SPACE.
- Powers, 36 of 289 (+16 MOCK): ADAPTATION, A_THOUSAND_CUTS, CACOPHONY, CONCOCT,
  CONTRACTILITY, DECREE_OF_ENTROPY, DECREE_OF_UNMAKING, DESPAIR,
  DEXTERITY_DOWN, FOCUS_DOWN, GRABBED, HEATSINKS, HIBERNATE,
  IMITATION_LEARNING, INKED, MELANCHOLY, NO_ESCAPE, ONE_FOR_ALL,
  ORB_GENERATOR, READ_THE_BONES, REFLECTIVE_FORTRESS, RESERVES,
  RESTORE_DEXTERITY, RESTORE_FOCUS, SHARP_EDGE, SOULBOUND, SOUL_WITHER, SOW,
  TAUNT, TEZCATARAS_BLIGHT, TORN, UNDERWORLD, UNSTABLE, UNSTEADY, VISUAL_ONLY,
  WINGED_JUMP (entries without their `_POWER` suffix).
- Relics, 7 of 306: CURSED_KETTLE, ENDLESS_APPETITE, GLOWING_ORB, INK_BOTTLE,
  MYSTERIOUS_COCOON, RED_VINE_TEA, VINE_BRACELET.
- Potions, 0 of 66 (+1 MOCK).

## Measurements (2026-12-07, one env, Windows 11, .NET 10 with roll-forward)

The first measurements of this backend. What failed then has been corrected since.

| What | Result |
|---|---|
| 20 random-policy runs, Ironclad, A0, default flags | 0 wins, average floor 5.25 (max 8), average reward -1.0, 0 engine errors, 0 truncations, 0 fallbacks |
| Steps per run | 68.1 on average (1,362 steps in 20 runs) |
| Speed | 186 steps/s while stepping; 51 steps/s including resets |
| `reset()` | 0.97 s on average (new process + `start_run`) |
| MaskablePPO, `make_masked_env(backend="game")`, `learn(512)` | ran: 512 steps, 10 episodes, 18.6 s |
| `tests/test_game_backend.py` | 28 passed in 18 s with `STS2_CLI_DIR` (5 characters x 2 random runs to game over, observation in space and non-empty mask at every step, same seed -> same run); 21 passed, 7 skipped without it |
| Full suite with `STS2_CLI_DIR` | 4,986 passed (4,958 before this backend) |

With random play episodes are short, so the ~1 s reset dominates (mostly
`start_run`, see [Parallel training](#parallel-training) for why more envs
help little).

Engine-side rejections seen in 15 longer exploratory runs (all five
characters), each handled by the fallback: `choose_option` NullReference (2),
Particle Wall "still in hand after action" (1), `buy_relic` NullReference (1).
No `unknown` or other unlisted decision appeared in those runs; no
`bundle_select` appeared either, so its mapping is covered by unit tests only.

The `buy_relic` NullReference was systematic then: every relic the bot tried to buy
in 20 runs failed this way (7 of 7), yet the purchase happened: gold was paid
and the relic was added (checked in 3 runs by leaving the shop and reading the
next state). The env took the reply as a rejection and its fallback
left the shop, so the rest of that visit was lost.

### Bot, BC and parallel training (2026-12-07)

Ironclad, A0, act 1 only (`--max-acts 1 --end-on-act-clear`), every
observation flag on. The bot / random rows ran side by side while the full
test suite was also running, so their times are under load.

| What | Result |
|---|---|
| Bot, 50 runs (`bot_eval.py`, seeds 10000-10049) | 16.0% wins (8/50), average floor 13.38 (max 17), 106 s (2.1 s/run) |
| Random, same seeds | 0% wins, average floor 5.28 (max 13), 73 s (1.5 s/run) |
| Bot, 20 runs (seeds 0-19) | 6 wins; 0 engine errors, 0 truncations; 7 fallbacks, all `buy_relic` (above) |
| `collect_bc_dataset.py --backend game`, 20 episodes, 2 workers | 28.8 s, 20 episodes kept, 2,583 steps, 6 wins; same keys, dtypes and shapes as a simulator collection; every recorded action is inside its mask |
| `bc_pretrain.py` 1 epoch on that file | loss 1.344, accuracy 0.527, about 10 s |
| `train_full_run.py --backend game`, 2,048 steps (`--n-steps` 2048 / 512 / 256) | N=1: 41 steps/s; N=4: 51-53 steps/s (rollout 38-41 s, 50 s wall with start-up); N=8: 56 steps/s; no `dotnet` process left (repeat N=4 run checked at 0, 2, 5 and 10 s) |
| Bare envs, random actions | 1 process: 47 steps/s with resets (186 while stepping); 4 processes: 169 steps/s |
| `tests/test_game_backend.py` | 49 passed in 41 s with `STS2_CLI_DIR`; 35 passed, 14 skipped without |
| Full suite with `STS2_CLI_DIR` | 5,007 passed in 9 min 32 s (4,986 before this stage) |
