"""Timings on one stream, to be run with no other load (Section 7.4): insertion, daily maintenance,
full recomputation of the keyword sets, full rebuild of the graph, related-item and search latency, and
the stream without the posting window. Writes results/timing_s<seed>.json.

    python -m experiments.timing 104
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from synth import generate
from . import evaluate as EV
from .replay import replay
from .run_seed import rebuild_time, samples


def main(seed, outdir="results"):
    out = {}
    C = generate(seed, 1.0)
    t0 = time.perf_counter()
    eng, xs = replay(C, None, seed, ckpt=False, keep_initial=False)
    out["stream_s"] = time.perf_counter() - t0
    n = eng.n_items
    it = eng.ins_time[:n] * 1000
    out["ins_ms"] = dict(p50=float(np.percentile(it, 50)), p95=float(np.percentile(it, 95)),
                         p99=float(np.percentile(it, 99)), mean=float(it.mean()), max=float(it.max()))
    out["day_ins"] = xs["day_ins"]
    out["day_maint"] = eng.stats["day_maint"]
    out["lpa_time"] = eng.stats["lpa_time"]
    out["day_N"] = eng.stats["day_N"]
    out["day_recheck"] = eng.stats["day_recheck"]
    t0 = time.perf_counter()
    for d in range(n):
        eng.exact_keywords(d)
    out["exact_all_s"] = time.perf_counter() - t0
    rng, nondup, gold_idx, q_idx = samples(C, seed)
    X, idf = EV.plain_tfidf(eng)
    X2 = EV.proposed_tfidf(eng)
    Wk = EV.kw_matrix(eng)
    Bk = EV.kw_matrix(eng, binary=True)
    A = EV.assoc_full(eng)
    from sklearn.decomposition import TruncatedSVD
    Z = TruncatedSVD(128, random_state=seed).fit_transform(X)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    rel = EV.related_eval(eng, C, q_idx, X, Z, Wk, Bk, A, seed, X2=X2)
    out["related_ms"] = {k: v["ms_per_query"] for k, v in rel.items()}
    t0 = time.perf_counter()                            # the graph: read the stored links of an item
    for q in q_idx:
        lk = eng.links[q]
        sorted(lk, key=lk.get, reverse=True)[:10]
    out["related_ms"]["Dynamic graph"] = 1000 * (time.perf_counter() - t0) / len(q_idx)
    queries = EV.make_queries(C, rng)
    se = EV.search_eval(eng, C, queries, EV.BM25(eng), EV.VSM(X, idf))
    out["search_ms"] = {k: {m: dict(ms=v["ms"], ms95=v["ms95"]) for m, v in se[k].items()} for k in ("event", "sub")}
    out["rebuild"] = {}
    for frac in (0.25, 0.5, 0.75, 1.0):
        k = int(C.N * frac)
        out["rebuild"][str(frac)] = dict(n=k, t=rebuild_time(C, k, None, seed))
    eng2, xs2 = replay(C, dict(P=10 ** 9, P_hub=10 ** 9), seed, ckpt=False, keep_initial=False)
    it2 = eng2.ins_time[: eng2.n_items] * 1000
    out["ins_ms_nocap"] = dict(p50=float(np.percentile(it2, 50)), p95=float(np.percentile(it2, 95)),
                               p99=float(np.percentile(it2, 99)), mean=float(it2.mean()))
    out["day_ins_nocap"] = xs2["day_ins"]
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"timing_s{seed}.json"), "w") as f:
        json.dump(out, f)
    di, dm = np.array(out["day_ins"][-90:]), np.array(out["day_maint"][-90:])
    print(f"insertion {out['ins_ms']['p50']:.2f} ms median, {out['ins_ms']['p99']:.2f} ms p99; "
          f"a day of updates {(di + dm).mean():.2f} s (last 90 days); "
          f"rebuild {out['rebuild']['1.0']['t']:.1f} s; recompute keyword sets {out['exact_all_s']:.1f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 104, sys.argv[2] if len(sys.argv) > 2 else "results")
