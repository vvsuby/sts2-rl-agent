# Entity token policy: behaviour cloning, PPO teacher, distilled student

A small policy for full Ironclad runs on the real game engine
([GAME_BACKEND.md](GAME_BACKEND.md)), built so a home GPU (RTX 3060/4060) can
train and run the deployed model:

1. **Behaviour cloning** on verified human replays (Spire Codex, v0.111.0 and
   v0.111.1, no console commands, no gameplay mods, single player).
2. **PPO teacher** (6.2M parameters) started from that, on a bigger GPU.
3. **Distillation** into the student (1.4M parameters) with the teacher
   labelling the states the student itself visits.

| Size | d_model | layers | heads | parameters |
|---|---|---|---|---|
| student | 128 | 4 | 4 | 1,419,138 |
| teacher | 256 | 6 | 8 | 6,154,498 |

## Model

`sts2_env/game/entities.py` turns one engine state into tokens: a global
token, hand cards, the deck (duplicates merged with a count), card offers,
enemies with their intents and powers, relics, potions, map nodes and options.
Each token has a hashed id (crc32 of the name, 4,096 buckets), a type, a slot
and its own numeric features.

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
git clone https://github.com/vvsuby/sts2-rl-agent.git && cd sts2-rl-agent
py -3.12 -m venv .venv && .venv/Scripts/python -m pip install -r requirements-train.txt \
    --extra-index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python -m pip install -e . --no-deps
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh   # engine + .NET 9.0.7
```

`setup_sts2_cli.sh` clones sts2-cli next to this repo, checks out fec723a,
applies `patches/sts2-cli-fec723a.patch`, copies the DLLs of the installed game
(Steam, main branch v0.111.1), builds, installs the .NET 9.0.7 runtime and
prints the variables to set:

```bash
export STS2_CLI_DIR=...   STS2_DOTNET=.../dotnet.exe   PYTHONUTF8=1
.venv/Scripts/python -m pytest -q tests/test_game_backend.py tests/test_entity_policy.py
```

The patch adds what replaying human runs needed: RNG access, the real game's
Harmony patches, reward queues, Godot stubs the newer game calls, and keeping
the rest site open after Miniature Tent. On .NET 10 the engine starts but its
Harmony patches fail silently, so runs differ; keep `STS2_DOTNET` on 9.0.7.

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

Example values, not tuned yet:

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

## Measured (2026-12-08, this PC)

| Check | Result |
|---|---|
| Fresh engine from `setup_sts2_cli.sh` | `test_game_backend.py` + `test_entity_policy.py`: 63 passed in 57 s |
| BC data | 10,114 samples from 46 runs |
| BC student | best validation accuracy 0.553 (371 samples) after ~5 epochs, overfits later |
| BC student, A10 Ironclad, 4 runs | floors 12, 6, 7, 14 (mean 9.75), no wins, no engine errors |
| PPO, 16 engines | ~300 decisions/s including updates |
| `next_moves` forecast (no roll) vs the move that came, 60 dev runs of long12, 2026-12-18 (`scripts/audit_actions.py`) | fixed follow-ups 3,668 / 3,679 (99.7%); at a roll the move that came was among the listed ones 389 / 396 (98.2%), mean chance given to it 0.49 over 2.07 options; conditions 155 / 180 (86%). Misses: stuns, forced moves, weights that change with the fight |
| until 2026-12-18: rolled `next_moves` vs the move actually rolled, 4 human A10 wins replayed | next turn: 408/417 (98%) predicted just before ending the turn, 382/414 (92%) at turn start; 2 turns ahead 244/271 (90%); 3 turns ahead 134/162 (83%). The 4 replays still reproduce exactly. |
