"""Engine regression after a change to the sts2-cli patch (sts2-cli's own rule: 5 runs per character,
none may crash or hang). Random legal actions through our client, Ascension 10:

    python scripts/regress_engine.py [runs per character]

Prints completed / engine errors / step limit per character and REGRESSION OK or FAILED."""
import json, logging, sys
import numpy as np
logging.disable(logging.WARNING)
from sts2_env.game.env import STS2GameEnv
n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
bad = 0
for ch in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder"):
    env = STS2GameEnv(character_id=ch, ascension_level=10, max_acts=3, reuse_engine=True)
    rng = np.random.default_rng(7)
    done = err = stuck = 0; floors = []; rolls = 0
    for r in range(n):
        env.reset(options={"run_seed": str(41000000 + r)})
        while True:
            for e in (env._state or {}).get("enemies") or []:
                steps = [m.get("step") for m in e.get("next_moves") or []]
                rolls += len(steps) != len(set(steps))
            c = env.entities()["cand_action"]
            a = int(c[rng.integers(len(c))]) if len(c) else int(np.flatnonzero(env.action_masks())[0])
            _, _, term, trunc, info = env.step(a)
            if term or trunc:
                err += bool(info.get("engine_error")); stuck += bool(info.get("truncated_by_max_steps"))
                done += not info.get("engine_error") and not info.get("truncated_by_max_steps"); floors.append(int(info["floor"]))
                break
    env.close()
    bad += err + stuck
    print(f"{ch:12s} completed {done}/{n}  engine errors {err}  step limit {stuck}  floors {floors}  states with a roll forecast {rolls}", flush=True)
print("REGRESSION", "OK" if bad == 0 else f"FAILED ({bad})")
