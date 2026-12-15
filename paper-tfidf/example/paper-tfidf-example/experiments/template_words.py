"""Template words left among the proposed top-10 keywords, by source type and by kind (words of the
whole source type, or of one source), with the reference keywords per original and the median IDF of
the type-level words (Section 7.2). Writes results/tmpl_by_type_s<seed>.json.

    python -m experiments.template_words 104
"""
import json
import os
import sys

import numpy as np

from synth import generate
from synth import generator as G, vocab as VC
from . import evaluate as EV
from .replay import replay
from .run_seed import samples


def main(seed, outdir="results"):
    C = generate(seed, 1.0)
    eng, _ = replay(C, None, seed, ckpt=False, keep_initial=False)
    _, nondup, gold_idx, _ = samples(C, seed)
    cls = C.vb.cls
    out = {}
    tot_bt = tot_bs = tot_n = 0
    idf = np.log((eng.N + 1.0) / (eng.df[: eng.V] + 1.0)) + 1.0
    core = np.flatnonzero(cls == G.C_CORE)
    for j, st in enumerate(VC.STYPES):
        ids = gold_idx[C.stype[gold_idx] == j]
        bt = bs = n = 0
        for d in ids:
            top = EV.score_variant(eng, d)[:10]
            bt += int((cls[top] == G.C_BT).sum())
            bs += int((cls[top] == G.C_BS).sum())
            n += len(top)
        tot_bt += bt
        tot_bs += bs
        tot_n += n
        gsz = float(np.mean([len(C.gold[i]) for i in nondup[C.stype[nondup] == j]]))
        out[st] = dict(type_level=100.0 * bt / n, source_specific=100.0 * bs / n, n_items=int(len(ids)),
                       gold_size=gsz, idf_type_level_median=float(np.median(idf[C.vb.bt_ids[st]])))
    out["All"] = dict(type_level=100.0 * tot_bt / tot_n, source_specific=100.0 * tot_bs / tot_n)
    out["idf_core_median"] = float(np.median(idf[core]))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"tmpl_by_type_s{seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 104, sys.argv[2] if len(sys.argv) > 2 else "results")
