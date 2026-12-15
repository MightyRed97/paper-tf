"""Run the replays of Section 7: the 15 streams of seeds 101-115, then the ablations (Table 8) and the
parameter sweeps (Fig. 8) on seeds 101-103. Each run writes results/<tag>_s<seed>.json; runs whose
file exists are skipped, so an interrupted batch can be restarted.

    python -m experiments.run_all                         # everything: 15 + 54 runs
    python -m experiments.run_all --tasks main --procs 6  # only the 15 streams
    python -m experiments.run_all --tasks abl --seeds 101 # one ablation stream
"""
import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

MAIN = list(range(101, 116))
SENS_SEEDS = [101, 102, 103]
ABL = {"abl_nosrc": dict(boiler=False), "abl_nofield": dict(a_title=1.0, a_tags=1.0),
       "abl_nosub": dict(sublinear=False), "abl_norefresh": dict(refresh=False),
       "abl_linkassoc": dict(mu_L=0.5), "abl_nocap": dict(P=10 ** 9, P_hub=10 ** 9)}
SENS = {}
for v in (5, 8, 12, 15):
    SENS[f"K{v}"] = dict(K=v)
for v in (0.02, 0.1, 0.2, 0.4):
    SENS[f"eps{v}"] = dict(eps=v)
for v in (50, 100, 200, 800):
    SENS[f"P{v}"] = dict(P=v)
for v in (0.1, 0.2, 0.5, 0.8):
    SENS[f"tb{v}"] = dict(theta_b=v)


def task(args):
    seed, mode, cfg, tag, outdir = args
    out = os.path.join(outdir, f"{tag}_s{seed}.json")
    if os.path.exists(out):
        return tag, seed, "exists"
    from . import run_seed
    t0 = time.perf_counter()
    try:
        run_seed.run(seed, 1.0, cfg, mode, tag, outdir)
    except Exception:
        import traceback
        with open(os.path.join(outdir, f"ERR_{tag}_s{seed}.txt"), "w") as f:
            f.write(traceback.format_exc())
        return tag, seed, "error"
    return tag, seed, f"{time.perf_counter() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="main,abl,sens", help="comma-separated: main, abl, sens")
    ap.add_argument("--seeds", default="", help="restrict to these seeds, e.g. 104 or 101,102")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    which = set(a.tasks.split(","))
    only = {int(s) for s in a.seeds.split(",") if s}
    tasks = []
    if "main" in which:
        tasks += [(s, "full", None, "main", a.out) for s in MAIN]
    if "abl" in which:
        tasks += [(s, "sens", cfg, tag, a.out) for tag, cfg in ABL.items() for s in SENS_SEEDS]
    if "sens" in which:
        tasks += [(s, "sens", cfg, tag, a.out) for tag, cfg in SENS.items() for s in SENS_SEEDS]
    if only:
        tasks = [t for t in tasks if t[0] in only]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(min(a.procs, max(1, len(tasks))), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(task, tasks):
            print(time.strftime("%H:%M:%S"), *r, flush=True)
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
