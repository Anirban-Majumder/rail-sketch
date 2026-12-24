"""Beat the slime mould: python entry.py city.json network.json

targets.py guesses what the city's real railway achieves; opt.py anneals the shortest network that beats the guess.
2 runs with different seeds go in 2 processes, and the shorter good one is kept."""
import json, os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[k] = "1"
import multiprocessing as mp
from multiprocessing.connection import wait

STEPS, FIRST, SEEDS = 80_000_000, 3_000_000, (1, 2)
GIVE_UP = 555                                          # seconds; a guard against a hang, never reached in a normal run


def goals(people, peaks):
    try:
        import targets as t
        g = [float(v) for v in t.targets(people, peaks)]
        if len(g) != 3 or any(v != v for v in g): raise ValueError("targets are not 3 numbers")
    except Exception as e:
        print("targets failed, using safe defaults:", repr(e), file=sys.stderr); g = [0.85, 1.34, 0.03]
    try:
        w = [float(v) for v in t.peak_chance(people, peaks)]
        if len(w) != len(peaks) or not all(0 < v <= 1 for v in w): raise ValueError("bad weights")
    except Exception as e:
        print("peak weights failed, using equal ones:", repr(e), file=sys.stderr); w = None
    return min(max(g[0], 0.05), 0.95), max(g[1], 1.1), min(max(g[2], 0.0), 1.0), w


def work(pipe, people, peaks, goal, seed):
    import opt
    for steps in (FIRST, STEPS):                       # a quick good network first, then the real one
        try: pipe.send((steps, seed, *opt.robust(people, peaks, *goal[:3], steps, seed, goal[3])))
        except Exception as e: print("seed", seed, "steps", steps, "failed:", repr(e), file=sys.stderr)
    pipe.close()


def main():
    t0 = time.time(); city = json.load(open(sys.argv[1])); people, peaks = city["people"], city["peaks"]; best = None

    def save(net):
        s = json.dumps(net); f = open(sys.argv[2], "w"); f.write(s); f.close()

    def gather(seeds):
        nonlocal best
        ctx = mp.get_context("spawn"); jobs, pipes = [], []
        for seed in seeds:
            a, b = ctx.Pipe(False); p = ctx.Process(target=work, args=(b, people, peaks, goal, seed), daemon=True); p.start(); b.close(); jobs.append(p); pipes.append(a)
        while pipes and time.time() - t0 < GIVE_UP:
            for a in wait(pipes, timeout=5):
                try: steps, seed, net, m = a.recv()
                except (EOFError, OSError): pipes.remove(a); continue
                print(f"{time.time() - t0:.0f}s seed {seed} steps {steps}", {k: round(float(v), 4) for k, v in m.items()}, file=sys.stderr, flush=True)
                key = (m["miss"], m["L"], seed)
                if best is None or key < best[0]: best = (key, net); save(net)
        for p in jobs:
            if p.is_alive(): p.terminate()

    try:
        import opt
        save(opt.simple(peaks))                        # something legal on disk before anything can go wrong
    except Exception as e:
        print("start failed:", repr(e), file=sys.stderr); save({"nodes": peaks, "links": [[i, i + 1] for i in range(len(peaks) - 1)], "peaks": list(range(len(peaks)))})
    goal = goals(people, peaks); print("goal", goal[:3], file=sys.stderr)
    try:
        gather(SEEDS)
        if best is None and time.time() - t0 < GIVE_UP / 3: gather([s + 10 for s in SEEDS])
    except Exception as e: print("search failed:", repr(e), file=sys.stderr)
    if best is None and time.time() - t0 < GIVE_UP / 3:                # no child process could do it: work here, 1 seed
        for steps in (FIRST, STEPS // 2):
            try: save(opt.robust(people, peaks, *goal[:3], steps, 1, goal[3])[0])
            except Exception as e: print("in-process run failed:", repr(e), file=sys.stderr)


if __name__ == "__main__":
    main()
