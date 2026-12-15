"""Compare result files with the paper's, value by value, leaving out timings (which depend on the
computer) and the parameter list.

    python -m experiments.compare                         # results/ against experiments/paper_results/
    python -m experiments.compare results/main_s104.json  # one file

A replay with the same seed reproduces the paper's values exactly; any difference is printed.
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper_results")
SKIP = {"cfg", "timing", "day_ins", "day_maint", "lpa_time", "ins_ms_p50", "ins_ms_p95", "ins_ms_p99",
        "ins_ms_mean", "t_exact", "ms", "ms95", "ms_per_query", "_t_simhash_s"}


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", "missing in one file"))
            else:
                walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"length {len(a)} != {len(b)}"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]", out)
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
        out.append((path, f"{a!r} != {b!r}"))


def compare(mine, theirs):
    with open(mine) as f, open(theirs) as g:
        out = []
        walk(json.load(f), json.load(g), "", out)
    return out


def main(args):
    files = []
    for a in args or ["results"]:
        files += sorted(glob.glob(os.path.join(a, "*.json"))) if os.path.isdir(a) else [a]
    files = [f for f in files if not os.path.basename(f).startswith(("timing_", "rebuild_"))]
    if not files:
        print("no result files found")
        return 1
    bad = 0
    for f in files:
        ref = os.path.join(PAPER, os.path.basename(f))
        if not os.path.exists(ref):
            print(f"{f}: no file of that name in {PAPER}")
            continue
        diffs = compare(f, ref)
        bad += bool(diffs)
        print(f"{f}: " + ("identical to the paper's run" if not diffs else f"{len(diffs)} differences"))
        for p, d in diffs[:10]:
            print(f"    {p}: {d}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
