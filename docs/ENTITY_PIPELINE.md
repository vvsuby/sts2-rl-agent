# Observations, network and training

A network for full Ironclad runs on the real game engine ([GAME_BACKEND.md](GAME_BACKEND.md)). The published model is the larger of two
sizes, called the teacher here: 11.5 million parameters, started from the imitation of human runs and then trained with PPO. The
smaller student learns from it, so that a home GPU (RTX 3060/4060) can train and run it. It is not published.

1. **Behaviour cloning** on verified human replays (Spire Codex, v0.111.0 and
   v0.111.1, no console commands, no gameplay mods, single player).
2. **PPO teacher** (11.5M parameters; 6.2M until 2026-12-11) started from that, on a bigger GPU.
3. **Distillation** into the student (4.1M parameters) with the teacher
   labelling the states the student itself visits.

| Size | d_model | layers | heads | parameters |
|---|---|---|---|---|
| student | 128 | 4 | 4 | 4,079,620 |
| teacher | 256 | 6 | 8 | 11,540,996 |

(Counted on 2026-12-24. About 5M of the teacher's are the two hashed name tables, which observation v4 brought.)

## Model

`sts2_env/game/entities.py` turns one engine state into tokens: a global
token, hand cards, the deck (duplicates merged with a count), card offers,
enemies with their intents and powers, relics, potions, map nodes and options.
Each token has a hashed id (crc32 of the name, 4,096 buckets), a type, a slot
and its own numeric features.

Observation v4 (2026-12-18) adds what every published agent shows its policy and
this one did not, each through a layer that starts at zero, so an older checkpoint
scores a state exactly as before until training gives the layer weights:

- **Piles.** In a fight every deck token says how many of its copies are in the
  draw, discard and exhaust pile and in hand; a card only the piles hold (a status
  card, a card made in the fight: 16% of pile cards in a sample) gets a deck token
  with count 0. The engine sends the draw pile sorted by id, not in draw order.
- **A second id row** (`hid2`, 16,384 rows). One hash into 4,095 rows gave 78 of
  the game's 624 cards a row shared with another card (`DEFEND_IRONCLAD` and
  `SHOCKWAVE`, `scripts/id_collisions.py`); two keys never share both rows.
- **Named numbers** (`_card_stats`, a 4,096-row table read at two rows per name):
  up to 8 (name, value) pairs per token from what the engine already sent and the
  encoder ignored: every card variable (cards drawn, Vulnerable applied, energy,
  HP loss ...), keywords, rarity, enchantment, relic and potion variables.

Later inputs, added the same way (a layer or a table row that starts at zero):

- **What an action does this turn** (`_forecast`, ten numbers per candidate): HP taken from the targets, kills, block
  against the damage that is coming, HP lost if the turn ended now and right after the action.
- **A committed card** (slot 21): the card a run has promised to build around (`--commit-frac`).
- **A card that is carried out more than once** (2026-12-24, named number `replays`): Replay from Soldier's Stew, Hidden
  Gem, Glam (the first play of a fight) and Spiral, and One-Two Punch, Duplicator, Throwing Axe. The engine asks the game
  (`Hook.ModifyCardPlayCount`), and the forecast counts damage and block that often. Before, a Strike after the Stew was
  announced with 6 and did 12.
- **A card known to be next** (2026-12-24, slot 22 of its deck token, 1 / place): cards the player has seen being put on
  top of the draw pile (by Headbutt, for one), until the pile is shuffled. The order of the other cards is
  not shown.

Each enemy also gets one token per move: the one it shows now (step 0) and a
forecast of what follows (`next_moves` in the state JSON). The patched engine
walks the monster's own state machine and reads no random stream: a fixed
follow-up is listed with chance 1 and the walk goes on, up to three turns;
where a roll decides, every move it can land on is listed with its chance
(the game's own branch weights, repeat limits and cooldowns included) and the
forecast ends there; a condition is judged on the state as it is now and
flagged `cond`. That is what a player who knows the monster can tell, the rule
AlphaDefect and SpireNet state for their policies; the walk is the one of
AlphaDefect-Public (MIT), written anew. The token carries 1 - chance in its
own column (`entities.MOVE_DOUBT`). Until 2026-12-18 the engine rolled the
moves ahead on a copy of the game's RNG, so the policy saw the true future
rolls: every checkpoint up to long12 was trained and measured that way, and
its numbers do not compare with later ones. Every legal action becomes a candidate that
points at a source and an optional target token.
`sts2_env/game/entity_model.py` runs a pre-LN transformer over the tokens and
scores each candidate from (source, target, action kind, global); the value
comes from the global token.

## Pointless moves masked

`sts2_env/game/env.py` never offers:

- Blood Potion at full HP (the game's only potion whose sole effect is a heal);
- resting at full HP, unless the player has Dream Catcher, Tiny Mailbox or
  Stone Humidifier (their rest bonuses make it worth it) or resting is the
  only option.

## Setup (Windows, Git Bash)

```bash
git clone https://github.com/vvsuby/spire-buildaround.git && cd spire-buildaround
py -3.12 -m venv .venv && .venv/Scripts/python -m pip install -r requirements-train.txt \
    --extra-index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python -m pip install -e . --no-deps
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh   # engine + .NET 9.0.7
```

`setup_sts2_cli.sh` clones sts2-cli next to this repo, checks out fec723a, applies the patches of `patches/` that it lists, copies the
DLLs of the installed game (Steam, v0.115.0), builds, installs the .NET 9.0.7 runtime and writes `env.sh`:

```bash
source env.sh   # in every new shell
.venv/Scripts/python -m pytest -q tests/test_game_backend.py tests/test_entity_policy.py
```

The first patch adds what replaying human runs needed: RNG access, the real game's
Harmony patches, reward queues, Godot stubs the newer game calls, and keeping
the rest site open after Miniature Tent. On .NET 10 the engine starts but its
Harmony patches fail silently, so runs differ; keep `STS2_DOTNET` on 9.0.7.

## The published network

`models/ironclad_a10.pt` (2026-12-31) is the mean of the main line's eight newest checkpoints at 1,290M decisions, taught once more to use the synergy marks (`scripts/teach_partners.py`, a few minutes). The last five looks as a team (the mean of their log-probabilities) won 3,880 of the 4,800 development runs, the last look alone 3,888, so no team was used. The code and the older notes call a key card a *promised card* or a *commitment*.

| Measured | Result | To repeat it |
|---|---|---|
| test seeds (2,000,000 to 2,004,799), each played once, best move each time, no search, no key card | 3,902 of 4,800 won (81.3%) | `scripts/eval_promise.py models/ironclad_a10.pt OUT.jsonl.gz --conds none,own --cards all --seeds 0:4800 --per-card 600 --base 2000000` |
| the same seeds with each of the 82 key cards, 600 runs a card | 39,409 of 49,200 won (80.1%) | the same command |
| 13 key cards, 2,400 of these seeds a card | 24,881 of 31,194 won (79.8%) | `--per-card 2400 --cards ...` with the cards of [DECKS.md](DECKS.md#results-by-key-card) |
| other seeds (3,000,000 to 3,004,799), no key card | 3,870 of 4,800 won (80.6%) | `--conds none --base 3000000` |
| the first 1,200 of them with search | 1,051 won (87.6%; 80.1% without) | `scripts/eval_search.py models/ironclad_a10.pt 600 OUT.json --rooms Boss,Elite,Monster --k 3 --worlds 4 --tau 0.02 --first 2000000`, then `--first 2000600` |
| dev seeds (1,000,000 to 1,004,799), on which networks were compared, in a fresh clone with the engine `setup_sts2_cli.sh` built | 3,888 of 4,800 won (81.0%), `results/eval/published_model_dev4800.json` | `scripts/eval_rules.py models/ironclad_a10.pt 4800 16 OUT.json none`, then `scripts/paired.py results/eval/published_model_dev4800.json OUT.json` |
| dev seeds, 13 key cards, 300 runs each | 3,100 of 3,900 won (79.5%), `results/eval/key_cards_13x300_v115.jsonl.gz` | the command at the end of [DECKS.md](DECKS.md#results-by-key-card) |

`scripts/train.sh` trains with the settings of the last stretch. The network itself cannot be made again with one command, for the settings changed on the
way. `runs/p20_temp`, the main line, stretch by stretch; the commit is the code of that stretch, and what is not named stayed as it was:

| From | Commit | What changed |
|---|---|---|
| before | | a new network of the same size as the old one learned to copy it (`--teach`, 8M decisions), then went on alone, held to it (13.6% of the dev runs won) |
| 15.7M | `5d4072f` | the main line begins: Adam 3.5e-5, Muon 7e-5, `configs/rewards_commit.json`; a quarter of the fresh runs promise one or two cards, half of these start with them |
| 65M | `f8270bb` | `--lam-fight 0.8`, `--ent-coef 0.017`, `--keep 0.05` |
| 144M | `9a1b598` | some runs start with cards that belong together (`--theme-frac 0.15`) |
| 165M | `9a1b598` | both learning rates halved |
| 215M | `b0b4835` | no such starts any more; `--floor-commit 0.4`, `--keep-card 0.02` |
| 290M | `2826d59` | the bonus for a promised card doubled (`configs/rewards_promise.json`) |
| 365M | `f6eaa29` | game v0.115.0, and an engine without the four rule errors that had helped the agent |
| 440M | `624f6d2` | no run starts with the promised card any more, and the network is told of the promise only outside fights; `--keep-event 0.05` |
| 490M | `40f18d6` | the bonus for upgraded cards and relics fades (2/3, 1/3 from 515M, none from 551M); four trial runs side by side up to 540M |
| 551M | `9637a4f` | the mean of the four, moved a quarter further from the start, and lessons at eight events (`scripts/teach_pages.py`); what a player remembers is told (`patches/sts2-cli-memory.patch`); `--act-mean 20 --kl-stop 0.15 --learn-share 0.5 --minibatch 1024` |
| 615M | | the mean of the main line and a copy trained with twice the learning rates (68.1% of the dev runs won) |
| 640M | `95488cd` | the network published on 2026-12-29 |
| 653M | `6e6a597` | cards on offer and shop relics that go with a promised card are marked, after a short lesson (`scripts/teach_partners.py`) |
| 715M | | both learning rates halved up to 740M, then back |
| 765M | `662305c` | the engine asks for cards inside effects when the game does (`patches/sts2-cli-order.patch`); a stricter table of what goes with a card (`sts2_env/game/partners.json`) |
| 790M | | a card reward ends when its card is taken (`patches/sts2-cli-rewards.patch`) |
| 1,015M | | both learning rates halved again |
| 1,140M | `006a80e` | the network published on 2026-12-30 |
| 1,165M | | `--ent-coef 0.010 --keep-card 0 --keep-event 0` |
| 1,172M | `2d3c8f1` | a promised card on offer is marked only until the deck holds one |
| 1,290M | | the published network: the mean of eight checkpoints, with the lesson of 653M once more (`scripts/teach_partners.py`: `empty`, `collect`, `fit`) |

[EXPERIMENTS.md](EXPERIMENTS.md) has the measurements behind each step.

## Data

Raw replays and the sample file are other players' data and stay out of git.
Either copy them over by hand, or fetch them again:

```bash
for b in v0.111.0 v0.111.1; do
  python scripts/codex_replays.py list $b data/replays/list_$b.json
  python scripts/codex_replays.py fetch data/replays/list_$b.json data/replays/$b --ascension 10 --wins
done
python scripts/replay_dataset.py --out data/bc_human.pt data/replays/*/*.ndjson
```

`replay_to_bc.py` replays each run command by command on the engine and drops
the attempts a player threw away by reloading a room (a reloaded room restarts
with the same RNG). A run that diverges keeps its samples up to the last map
choice before the divergence.

## Training

The settings of the published network's last stretch are in `scripts/train.sh`. The commands of the first pipeline, with example values:

```bash
T="python scripts/train_entity.py"
$T bc      --data data/bc_human.pt --size teacher --out runs/bc_teacher.pt --epochs 5
$T ppo     --init runs/bc_teacher.pt --out runs/teacher --anchor-coef 0.1 --envs 16 --steps 2e7
$T distill --teacher runs/teacher/last.pt --size student --out runs/student --envs 16 --steps 5e6
$T eval    --ckpt runs/student/last.pt --episodes 50
```

- `ppo` and `distill` run one engine per worker process; start `--envs` at the
  CPU's physical core count.
- `--anchor-coef` keeps PPO close to the behaviour-cloned policy (KL penalty)
  while the value head warms up.
- `distill` lets the teacher act at first and hands control to the student
  over `--handover` steps.
- Each run folder holds `log.jsonl` (one line per update) and `last.pt`.

From long13 (2026-12-18) `ppo` runs with three more switches; the measurements behind
them are in `results/diag/20261218/README.md`:

- `--asc-curriculum`: each fresh run's ascension is drawn around the highest one the
  sampling policy still wins at (at least 15% of its last 200 runs): 30% one above,
  20% two above, 20% at it, 10% below, 10% Ascension 10, 10% spread lower. Trained at
  Ascension 10 alone the policy won 0.05% of its training runs, so the win reward did
  not act and floors and boss milestones made up the return; at Ascension 0 the same
  policy won 35%. Evaluation stays at Ascension 10.
- `--floor 0.05`: an Elite node, Smith and card removal had sunk to a probability near
  zero (0.01%, 0 of 582, 0.07%) and could never be tried again. A logit offset per
  option is steered after each update so its mean probability stays near the floor
  and returns to 0 as the policy's own logits rise (`hold_open`).
- `--floor-commit 0.5` (with `--floor` and `--commit-frac`): the same offset for taking or buying a committed card the
  deck does not hold yet. After 10M steps of commitment runs without it, cards the policy never takes anyway
  (CORRUPTION, DARK_EMBRACE, FEED) were still never taken, so nothing could be learned about them (2026-12-22).
- `--rewards configs/rewards_invest.json` (from long14): the floor alone did not hold.
  In long13 the learner kept pushing Smith and elites down until their offsets reached
  the cap, and Ascension 10 lost 1.7 floors in 5M steps. The advantage looks about six
  floors ahead and the critic had never seen what an upgraded deck is worth, so a rest
  (HP now) beat a Smith every time. The file adds 0.06 per upgraded card and 0.05 per
  relic next to 0.02 per floor; a step is paid the change, what a run starts with earns
  nothing (`STS2GameEnv._build_worth`). 35 updates later the policy chose Smith at 71%
  of the rest sites where it had the HP and elites at 22%, and both offsets were back
  at 0. AlphaDefect's logs describe the same wall and the same kind of bonus, set to 0
  again later; the plan here is the same.
- `--kl-target 0.006`: the learning rate follows the policy change per update.

Collection (`--overlap`, `train_entity.SharedCollector`, from 2026-12-18): each engine
worker writes its observation into its row of a shared memory block, samples from the
logits the acting model writes back and keeps its own trajectory; the main process only
copies the waiting rows to the GPU, in the smallest CUDA graph that holds them, and
long observations (a map, a shop) go in a forward of their own. `cut()` hands the
trajectories to the learner; it raises with a state dump when no worker has sent
anything for 180 s. `--alternate` makes the engines wait during the update instead.
With 40 engines on this PC (same start, cycles from the third update on): overlap
2,120 steps/s (`--infer-wait-ms 1 --infer-frac 0.5`) to 1,900 (6 ms / 0.9), alternate
1,700 to 1,830; 48 engines give no more than 40. Before the change, and before the
engine waits were fixed (docs/GAME_BACKEND.md), the same run made 1,100. The log has
`ms_fwd`, `rows_per_fwd`, `w_model` / `w_step` / `w_end` (where the workers' time went),
`step_max_s`, `cut_s` and `engine_errors`.

`scripts/train_segments.sh` trains a run in segments and evaluates between them
(dev 300 at Ascension 10, dev 100 at Ascension 0, compared run by run with a baseline).

## Measured (2026-12-08, this PC)

The parameter counts, samples and speeds of this table are those of that day; [EXPERIMENTS.md](EXPERIMENTS.md) has what came after.

| Check | Result |
|---|---|
| Fresh engine from `setup_sts2_cli.sh` | `test_game_backend.py` + `test_entity_policy.py`: 63 passed in 57 s |
| BC data | 10,114 samples from 46 runs (41 gave samples; the corrected engine follows 36 of the 46 to the end) |
| BC student | best validation accuracy 0.553 (371 samples) after ~5 epochs, overfits later |
| BC student, A10 Ironclad, 4 runs | floors 12, 6, 7, 14 (mean 9.75), no wins, no engine errors |
| PPO, 16 engines | ~300 decisions/s including updates |
| `next_moves` forecast (no roll) vs the move that came, 60 dev runs of long12, 2026-12-18 (`scripts/audit_actions.py`) | fixed follow-ups 3,668 / 3,679 (99.7%); at a roll the move that came was among the listed ones 389 / 396 (98.2%), mean chance given to it 0.49 over 2.07 options; conditions 155 / 180 (86%). Misses: stuns, forced moves, weights that change with the fight |
| until 2026-12-18: rolled `next_moves` vs the move actually rolled, 4 human A10 wins replayed | next turn: 408/417 (98%) predicted just before ending the turn, 382/414 (92%) at turn start; 2 turns ahead 244/271 (90%); 3 turns ahead 134/162 (83%). The 4 replays still reproduce exactly. |
