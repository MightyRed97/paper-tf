"""Replay one generated stream through the engine and evaluate it; writes results/<tag>_s<seed>.json.

    python -m experiments.run_seed 104            # the reported stream of the paper (about 5 minutes)
    python -m experiments.run_seed 1 0.2          # the development stream at a fifth of the volume
"""
import json
import os
import sys
import time

import numpy as np

from synth import generator as G, vocab as VC
from synth import generate
from . import evaluate as EV
from .replay import new_engine, replay


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def corpus_stats(C, eng):
    """Table 1 and the coverage and concentration of template and topical terms (Section 4.2)."""
    out = {}
    L = np.array([len(it["title"]) + len(it["body"]) + len(it["tags"]) for it in C.items])
    U = eng.r_terms.lengths()
    leaked = np.array([it["leaked"] for it in C.items])
    for j, name in enumerate(VC.STYPES):
        m = C.stype == j
        out[name] = dict(sources=VC.N_SOURCES[name], items=int(m.sum()), share=float(m.mean()),
                         tokens=float(L[m].mean()), uniq=float(U[m].mean()), dup=float((C.dup_of[m] >= 0).mean()),
                         leaked=float(leaked[m].mean()), event=float((C.event[m] >= 0).mean()),
                         tags=float(np.mean([len(C.items[i]["tags"]) > 0 for i in np.flatnonzero(m)])))
    out["All"] = dict(sources=len(C.sources), items=int(C.N), share=1.0, tokens=float(L.mean()), uniq=float(U.mean()),
                      dup=float((C.dup_of >= 0).mean()), leaked=float(leaked.mean()), event=float((C.event >= 0).mean()),
                      tags=float(np.mean([len(it["tags"]) > 0 for it in C.items])))
    V, S = eng.V, eng.S
    out["V"] = int(C.vb.V)
    out["V_used"] = int((eng.df[:V] > 0).sum())
    out["n_events"] = int(len(np.unique(C.event[C.event >= 0])))
    sizes = np.bincount(C.event[C.event >= 0])
    sizes = sizes[sizes > 0]
    out["event_size_median"] = float(np.median(sizes))
    out["event_size_max"] = int(sizes.max())
    out["gold_size_mean"] = float(np.mean([len(g) for g in C.gold]))
    cls = C.vb.cls
    dfs = eng.dfs[:S, :V]
    cov = dfs / np.maximum(eng.Ns[:S, None], 1)
    rho = dfs / np.maximum(eng.df[None, :V], 1)
    topical = np.isin(cls, [G.C_CORE, G.C_SUB, G.C_ALT])
    best = np.argmax(np.where(topical[None, :], cov, -1), axis=1)
    out["topical_max_cov"] = [float(cov[s, best[s]]) for s in range(len(C.sources))]
    out["topical_max_rho"] = [float(rho[s, best[s]]) for s in range(len(C.sources))]
    own_cov, own_rho = [], []
    for s, src in enumerate(C.sources):
        own_cov += cov[s, src.bsrc].tolist()
        own_rho += rho[s, src.bsrc].tolist()
    out["template_cov"] = own_cov
    out["template_rho"] = own_rho
    out["template_b"] = [float(1 - r ** 2 * min(1, c / eng.cfg["theta_b"])) for c, r in zip(own_cov, own_rho)]
    out["topical_b"] = [float(1 - r ** 2 * min(1, c / eng.cfg["theta_b"])) for c, r in
                        zip(out["topical_max_cov"], out["topical_max_rho"])]
    return out


def examples(eng, C, gold_idx):
    """Table 2: the first sampled item of three source types whose template leaked into the body."""
    vb = C.vb
    out = []
    for st in ("GOV", "NEWS", "PAT"):
        j = VC.STYPES.index(st)
        for d in gold_idx:
            if C.stype[d] == j and C.items[d]["leaked"]:
                plain = EV.score_variant(eng, d, fw=False, sub=False, boiler=False)[:8]
                prop = EV.score_variant(eng, d)[:8]
                out.append(dict(stype=st, id=int(d), topic=VC.TOPICS[C.topic[d]][0],
                                title=[vb.tok[t] for t in C.items[d]["title"]],
                                plain=[vb.tok[t] for t in plain], prop=[vb.tok[t] for t in prop],
                                gold=[vb.tok[t] for t in C.gold[d]],
                                plain_cls=[int(vb.cls[t]) for t in plain], prop_cls=[int(vb.cls[t]) for t in prop]))
                break
    return out


def emerging(eng, C, day_part_counts):
    """Fig. 7(c): items placed per day in the partitions whose items are mostly about the low-altitude
    economy, and the first day the hot rule of Section 5.7 flags them."""
    part = eng.part[: C.N]
    labs = np.unique(part[part >= 0])
    maj = {}
    for p in labs:
        m = part == p
        maj[int(p)] = int(np.bincount(C.topic[m], minlength=G.N_TOPICS).argmax())
    t8 = [p for p, t in maj.items() if t == 8]
    days = len(day_part_counts)
    series = np.zeros(days)
    for d, (u, c) in enumerate(day_part_counts):
        for p, k in zip(u.tolist(), c.tolist()):
            if p in t8:
                series[d] += k
    truth = np.bincount(C.day[C.topic == 8], minlength=days)[:days]
    flag = -1                       # 7-day count at least 30 and 3x the weekly mean of the 4 weeks before
    for d in range(35, days):
        w7 = series[d - 6:d + 1].sum()
        base = series[d - 34:d - 6].sum() / 4.0
        if w7 >= 30 and w7 >= 3 * max(base, 1.0):
            flag = d
            break
    vb = C.vb
    kf = eng.cooc.kf[: eng.V]
    top = []
    for p in t8:
        terms = np.flatnonzero(eng.label[: eng.V] == p)
        top.append([vb.tok[t] for t in terms[np.argsort(-kf[terms])][:8]])
    first_t8 = int(np.flatnonzero(series > 0)[0]) if (series > 0).any() else -1
    return dict(series=series, truth=truth, flag_day=flag, partitions=t8, top_terms=top, first_day=first_t8,
                n_partitions=len(labs), majority=maj)


def rebuild_time(C, n_items, cfg, seed):
    """Time of a full rebuild of keyword sets, keyword postings, co-occurrence counts and links over the
    first n_items items with their statistics (the term vectors of the items are prepared beforehand)."""
    eng = new_engine(C, cfg, seed, keep_initial=False)
    eng._ensure_items(n_items)
    for d in range(n_items):
        it = C.items[d]
        terms, tfw, raw, body = eng.vectors(it["title"], it["tags"], it["body"])
        eng.r_terms.append(terms)
        eng.r_tfw.append(tfw)
        eng.r_raw.append(raw)
        eng.r_body.append(body)
        eng.src[d] = C.src[d]
        eng.alive[d] = True
        eng.links.append({})
    eng.n_items = n_items
    t0 = time.perf_counter()
    for d in range(n_items):
        terms = eng.r_terms[d]
        eng.df[terms] += 1
        eng.dfs[eng.src[d], terms] += 1
        eng.Ns[eng.src[d]] += 1
    eng.N = n_items
    for d in range(n_items):
        terms, sc = eng.score(d)
        kt, kw, sk, sk1 = eng.topk(terms, sc)
        eng.kwt[d, :len(kt)] = kt
        eng.kww[d, :len(kt)] = kw
        eng.kwn[d] = len(kt)
        for t, w in zip(kt.tolist(), kw.tolist()):
            eng.pk.append(t, d, w)
        if len(kt):
            eng.cooc.add(kt, 1)
    for d in range(n_items):
        sup, vals = eng.expand(eng.kw_terms(d), eng.kw_weights(d))
        cand, rr, _ = eng.candidates(sup, vals, d)
        eng.make_links(d, cand, rr)
    return time.perf_counter() - t0


def samples(C, seed):
    """The items evaluated (Section 7.1): 1,500 originals with at least three reference keywords for
    keyword quality and 1,000 originals for related items, and the generator of the queries."""
    rng = np.random.default_rng(seed + 5)
    nondup = np.flatnonzero(C.dup_of < 0)
    goldok = nondup[np.array([len(C.gold[i]) >= 3 for i in nondup])]
    gold_idx = rng.choice(goldok, 1500, replace=False)
    q_idx = rng.choice(nondup, 1000, replace=False)
    return rng, nondup, gold_idx, q_idx


def run(seed, scale=1.0, cfg=None, mode="full", tag="main", outdir="results"):
    T = {}
    t0 = time.perf_counter()
    C = generate(seed, scale)
    T["generate"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    eng, xs = replay(C, cfg, seed, ckpt_every=60 if mode == "full" else 10 ** 6, ckpt=True)
    T["stream"] = time.perf_counter() - t0
    rng, nondup, gold_idx, q_idx = samples(C, seed)
    res = dict(seed=seed, scale=scale, cfg=eng.cfg, mode=mode)
    early = nondup[C.day[nondup] < 30]
    early = early[np.array([len(C.gold[i]) >= 3 for i in early])]
    res["kw_early"] = EV.kw_quality(eng, C, early, only=("Proposed", "Maintained (lazy)", "Frozen at insertion"))
    res["n_early"] = int(len(early))
    res["kw"] = EV.kw_quality(eng, C, gold_idx) if mode == "full" else EV.kw_quality(
        eng, C, gold_idx, only=("Proposed", "Maintained (lazy)", "Frozen at insertion"))
    X, idf = EV.plain_tfidf(eng)
    Wk = EV.kw_matrix(eng)
    Bk = EV.kw_matrix(eng, binary=True)
    A = EV.assoc_full(eng)
    if mode == "full":
        from sklearn.decomposition import TruncatedSVD
        t0 = time.perf_counter()
        Z = TruncatedSVD(128, random_state=seed).fit_transform(X)
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        T["lsa_fit"] = time.perf_counter() - t0
    else:
        Z = np.zeros((C.N, 2))
    X2 = EV.proposed_tfidf(eng) if mode == "full" else None
    res["related"] = EV.related_eval(eng, C, q_idx, X, Z, Wk, Bk, A, seed, light=(mode != "full"), X2=X2)
    res["overlap_exact_top10"] = EV.exact_top_overlap(eng, q_idx[:300], Wk, A)
    queries = EV.make_queries(C, rng)
    bm = EV.BM25(eng)
    vsm = EV.VSM(X, idf)
    res["search"] = EV.search_eval(eng, C, queries, bm, vsm)
    n = eng.n_items
    kf = eng.cooc.kf[: eng.V]
    lab = eng.label[: eng.V]
    res["index"] = dict(bm25_postings=int(bm.nnz), kp_postings=int(eng.kwn[:n].sum()),
                        kp_slots=int(eng.pk.n[: eng.V].sum()), links=int(sum(len(l) for l in eng.links)),
                        assoc_edges=int(A.nnz), keyword_points=int((kf > 0).sum()),
                        keyword_points_cmin=int((kf >= eng.cfg["c_min"]).sum()),
                        n_communities=int(len(np.unique(lab[lab >= 0]))))
    if mode == "full":
        res["dedup"] = EV.dedup_eval(eng, C, seed)
    else:
        dup = eng.dup[:n]
        p = dup >= 0
        corr = p & (C.root[np.maximum(dup, 0)] == C.root)
        res["dedup"] = {"Proposed (graph gate + check)": dict(
            P=float(corr.sum() / max(1, p.sum())), R=float((corr & (C.dup_of >= 0)).sum() / (C.dup_of >= 0).sum()))}
    res["storage"] = EV.storage_eval(eng, C, q_idx, rng)
    part = eng.part[:n]
    ok = part >= 0
    res["nmi_part_topic"] = EV.nmi(part[ok], C.topic[ok])
    res["nmi_part_sub"] = EV.nmi(part[ok], C.sub[ok])
    st = eng.stats
    it = eng.ins_time[:n] * 1000
    res["stream"] = dict(ins_ms_p50=float(np.percentile(it, 50)), ins_ms_p95=float(np.percentile(it, 95)),
                         ins_ms_p99=float(np.percentile(it, 99)), ins_ms_mean=float(it.mean()),
                         day_ins=xs["day_ins"], day_maint=st["day_maint"], day_recheck=st["day_recheck"],
                         day_changed=st["day_changed"], day_drift=st["day_drift"], day_N=st["day_N"],
                         lpa_time=st["lpa_time"], ckpt=xs["ckpt"])
    if mode == "full":
        res["corpus"] = corpus_stats(C, eng)
        res["examples"] = examples(eng, C, gold_idx)
        res["emerging"] = emerging(eng, C, xs["day_part_counts"])
    T["total"] = sum(T.values())
    res["timing"] = T
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{tag}_s{seed}.json"), "w") as f:
        json.dump(jsonable(res), f)
    return res, eng, C


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 104
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    outdir = sys.argv[3] if len(sys.argv) > 3 else "results"
    t0 = time.perf_counter()
    res, eng, C = run(seed, scale, outdir=outdir)
    print(f"stream {seed}: {C.N} items, {time.perf_counter() - t0:.0f} s; keyword P@10 "
          f"{res['kw']['Proposed']['P@10']:.3f}, links nDCG@10 {res['related']['Dynamic graph']['nDCG10']:.3f}, "
          f"repost recall {res['dedup']['Proposed (graph gate + check)']['R']:.3f}")
