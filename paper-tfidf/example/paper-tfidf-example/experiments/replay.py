"""Replay a generated stream through the engine day by day, as in Section 7 of the paper."""
import time

import numpy as np

from kpgraph import KPGraph


def new_engine(C, cfg=None, seed=0, keep_initial=True, track=False):
    """An engine whose term and source numbers are those of the generator."""
    eng = KPGraph(cfg, seed=seed, vocab=C.vb.tok, keep_initial=keep_initial, track=track)
    for s in C.sources:
        eng.add_source(s.id, s.name, s.stype)
    return eng


def checkpoint(eng, day, out):
    """Agreement of the maintained keyword sets and of the sets kept from insertion with a
    recomputation under the current statistics (Table 5 and Fig. 6(b))."""
    t0 = time.perf_counter()
    n = eng.n_items
    jl, jf = np.zeros(n), np.zeros(n)
    for d in range(n):
        a = set(eng.exact_keywords(d)[0].tolist())
        for arm, store in ((eng.kw_terms(d), jl), (eng.kw_initial(d), jf)):
            b = set(arm.tolist())
            store[d] = len(a & b) / max(1, len(a | b))
    out.append(dict(day=day, N=eng.N, jac_lazy=float(jl.mean()), jac_frozen=float(jf.mean()),
                    same_lazy=float((jl == 1).mean()), same_frozen=float((jf == 1).mean()),
                    t_exact=time.perf_counter() - t0))


def replay(C, cfg=None, seed=0, ckpt_every=60, ckpt=True, keep_initial=True):
    """Insert the items of every day, then run the end-of-day step; returns the engine and the
    driver's own records (time of the insertions per day, partitions of the day's items, checkpoints)."""
    eng = new_engine(C, cfg, seed, keep_initial)
    xs = dict(day_ins=[], day_part_counts=[], ckpt=[])
    day = C.day
    n = C.N
    i = 0
    last = int(day.max())
    for dd in range(last + 1):
        t0 = time.perf_counter()
        j = i
        while j < n and day[j] == dd:
            it = C.items[j]
            eng.insert(int(C.src[j]), it["title"], it["tags"], it["body"], day=dd, t=float(C.t[j]))
            j += 1
        xs["day_ins"].append(time.perf_counter() - t0)
        xs["day_part_counts"].append(np.unique(eng.part[i:j], return_counts=True))
        i = j
        eng.end_of_day(dd)
        if ckpt and ((dd + 1) % ckpt_every == 0 or dd == last):
            checkpoint(eng, dd, xs["ckpt"])
    return eng, xs
