"""sts2-cli's regression (5 random runs per character, all must finish) for an engine copy, on this PC's
.NET 9 runtime, and a comparison: the same seeds and the same random choices on engine A and engine B must
end on the same floor with the same result (B may have keep_room_saves on: capturing must not change a run).
Run from the repository root:  python scripts/engine_regression.py CLI_A CLI_B [B_KEEPS_ROOM_SAVES 0/1]"""
import logging
import random
import sys

sys.path.insert(0, ".")
logging.disable(logging.WARNING)
import os  # noqa: E402

from sts2_env.game.env import STS2GameEnv  # noqa: E402

cli_a, cli_b = sys.argv[1], sys.argv[2]
keep = len(sys.argv) > 3 and sys.argv[3] == "1"


def play(cli, char, seed, keep_saves):
    os.environ["STS2_CLI_DIR"] = cli
    env = STS2GameEnv(character_id=char, ascension_level=0, max_acts=3)
    env.reset(options={"run_seed": seed})
    if keep_saves:
        env._client.request({"cmd": "keep_room_saves", "on": True})
    rng = random.Random(seed)
    saves = 0
    for step in range(4000):
        legal = sorted(env._legal())
        _, _, term, trunc, info = env.step(int(rng.choice(legal)) if legal else 0)
        if keep_saves and (env._state or {}).get("decision") == "map_select" and step % 7 == 0:
            saves += env._client.request({"cmd": "get_room_save"}).get("type") == "room_save"
        if term or trunc:
            break
    out = (env.total_floor, bool(info.get("player_won")), bool(term), info.get("engine_error"), step)
    env.close()
    return out, saves


bad = same = 0
for char in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder"):
    done = 0
    for i in range(5):
        seed = f"reg{char}{i}"
        a, _ = play(cli_a, char, seed, False)
        b, n = play(cli_b, char, seed, keep)
        ok = a[2] and b[2] and not a[3] and not b[3]
        done += b[2] and not b[3]
        same += a[:3] == b[:3]
        bad += not ok or a[:3] != b[:3]
        print(f"{char} {seed}: A floor {a[0]} won {a[1]} finished {a[2]} err {a[3]} steps {a[4]} | "
              f"B floor {b[0]} won {b[1]} finished {b[2]} err {b[3]} steps {b[4]} room saves read {n} | same {a[:3] == b[:3]}", flush=True)
    print(f"{char}: Completed: {done}/5", flush=True)
print(f"SUMMARY: runs with the same end on both engines {same}/25, problems {bad}", flush=True)
