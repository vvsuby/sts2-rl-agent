"""Where the collector's main loop spends its time: cProfile over one stretch of collection.

    python scripts/profile_collect.py ENGINES DECISIONS SCRATCH_DIR CKPT

2026-12-18, 32 engines: 1,679 decisions/s; 35% waiting for the GPU, 17% waiting for engines, 13% reading
the workers' pipes. 48 engines: 1,857/s (the loop itself is the limit)."""
import cProfile, io, json, os, pstats, sys, time
sys.path.insert(0, "scripts")
import torch
torch.set_num_threads(1)
import train_entity as T

def main():
    envs = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24000
    dev = "cuda"
    model = T.load(sys.argv[4], dev).eval()
    kw = dict(character_id="Ironclad", ascension_level=10, max_acts=3, reward_shaping=True, prefetch_reset=True, reuse_engine=True,
              rewards=json.load(open("configs/rewards_clear_first.json")), ascension_file=os.path.join(sys.argv[3], "ascension.json"))
    json.dump({"probs": [0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.0, 0.0, 0.0, 0.1]}, open(kw["ascension_file"], "w"))
    col = T.Collector(envs, kw, 0)
    col.collect(model, 6000)                      # warm-up: graphs captured, engines past the first floors
    t = time.time(); pr = cProfile.Profile(); pr.enable()
    trajs = col.collect(model, n)
    pr.disable(); dt = time.time() - t
    steps = sum(len(v) for v in trajs.values())
    print(f"{envs} engines: {steps} decisions in {dt:.1f}s = {steps / dt:.0f}/s")
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(22)
    for ln in s.getvalue().splitlines():
        if ln.strip() and (ln.lstrip()[0].isdigit() or "ncalls" in ln):
            print(ln[:150])
    col.close()

if __name__ == "__main__":
    main()
