# Game backend (sts2-cli)

`STS2GameEnv` (`sts2_env/game/`) runs the full-run environment on the real
game code instead of the Python simulator. It drives
[sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT, by wuhao21), which runs
Slay the Spire 2's own `sts2.dll` headless and talks JSON over stdin/stdout.
sts2-cli is an external dependency: nothing of it, and nothing of the game, is
copied into this repository.

The env exposes the same observation `Dict` (built by
`_build_observation_space` from the same `include_*` flags), the same
`Discrete(157)` action space laid out by `_LAYOUT`, `action_masks()` and the
same info keys as `STS2RunEnv`, so checkpoints and scripts work with either
backend.

## Install

Needs Slay the Spire 2 installed through Steam (sts2-cli copies its DLLs) and a
.NET 9+ SDK.

```bash
git clone https://github.com/wuhao21/sts2-cli.git
cd sts2-cli
git checkout fec723a        # the commit this backend was written against
./setup.sh                  # copies the game DLLs into lib/, patches them, builds
export STS2_CLI_DIR=$PWD
```

On Windows run `setup.sh` from Git Bash. The client starts
`dotnet <STS2_CLI_DIR>/src/Sts2Headless/bin/<config>/<tfm>/Sts2Headless.dll`
directly (not `dotnet run`). The build targets net9.0; on a machine that only
has a newer runtime (e.g. .NET 10) it needs `DOTNET_ROLL_FORWARD=Major`, which
the client sets for the engine process unless the variable is already set.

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

`--backend sim` is the default everywhere. `train_full_run.py` still runs its
50-episode random baseline before and 100-episode evaluation after training.
`collect_bc_dataset.py --backend game` is refused: the heuristic bot reads
simulator internals. `bc_pretrain.py` needs no flag (same spaces).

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

## Action mapping

| Decision | Slots | Sends |
|---|---|---|
| `combat_play` | 0 end turn, 1-10 card, 11-60 card x target, 61-114 potion x target | `end_turn`, `play_card`, `use_potion` |
| `card_select` (any phase) | 0 confirm / skip, 1+i card i | `select_cards`, `skip_select` |
| `map_select` | 115-119 | `select_map_node` for choices 0-4 |
| `card_reward` | 120-122 pick 0-2, 123 skip, 124-126 pick 3-5 | `select_card_reward`, `skip_card_reward` |
| `bundle_select` | 120-122 | `select_bundle` |
| `shop` | 130 leave, 131-139 | `leave_room`, `buy_card` / `buy_relic` / `buy_potion` / `remove_card` |
| `rest_site` | 140-144 | `choose_option` on enabled options |
| `event_choice` | 145-148 | `choose_option` on unlocked options |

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
- `future_intents` (whole slice): the monster AI state machine is not exposed.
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

| What | Result |
|---|---|
| 20 random-policy runs, Ironclad, A0, default flags | 0 wins, average floor 5.25 (max 8), average reward -1.0, 0 engine errors, 0 truncations, 0 fallbacks |
| Steps per run | 68.1 on average (1,362 steps in 20 runs) |
| Speed | 186 steps/s while stepping; 51 steps/s including resets |
| `reset()` | 0.97 s on average (new process + `start_run`) |
| MaskablePPO, `make_masked_env(backend="game")`, `learn(512)` | ran: 512 steps, 10 episodes, 18.6 s |
| `tests/test_game_backend.py` | 28 passed in 18 s with `STS2_CLI_DIR` (5 characters x 2 random runs to game over, observation in space and non-empty mask at every step, same seed -> same run); 21 passed, 7 skipped without it |
| Full suite with `STS2_CLI_DIR` | 4,986 passed (4,958 before this backend) |

With random play episodes are short, so the ~1 s process start dominates; run
several envs (`--n-envs`) to overlap it.

Engine-side rejections seen in 15 longer exploratory runs (all five
characters), each handled by the fallback: `choose_option` NullReference (2),
Particle Wall "still in hand after action" (1), `buy_relic` NullReference (1).
No `unknown` or other unlisted decision appeared in those runs; no
`bundle_select` appeared either, so its mapping is covered by unit tests only.
