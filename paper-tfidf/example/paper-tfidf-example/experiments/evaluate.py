"""Evaluations of a replayed stream (Section 7 of the paper): keyword quality, related items, search,
duplicates and storage placement, with the baselines of Tables 3, 4, 6 and 7."""
import time

import numpy as np
import scipy.sparse as sp

from kpgraph import rrf
from synth import generator as G


# ------------------------------------------------------------------ keyword extraction (Table 3)
def textrank(seq, K, window=2, damping=0.85, iters=100, tol=1e-4):
    """TextRank over single words with an unweighted co-occurrence graph of the given window."""
    u, inv = np.unique(seq, return_inverse=True)
    n = len(u)
    if n == 0:
        return u
    rows, cols = [], []
    for w in range(1, window):
        a, b = inv[:-w], inv[w:]
        m = a != b
        rows.append(a[m])
        cols.append(b[m])
    r = np.concatenate(rows + cols)
    c = np.concatenate(cols + rows)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    A.data[:] = 1.0                                   # unweighted graph, as in the original TextRank
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1.0
    M = sp.diags(1.0 / deg) @ A                       # row-stochastic
    x = np.full(n, 1.0 / n)
    for _ in range(iters):
        x2 = (1 - damping) + damping * (M.T @ x)
        if np.abs(x2 - x).sum() < tol:
            x = x2
            break
        x = x2
    o = np.argsort(-x, kind="stable")[:K]
    return u[o]


def score_variant(eng, d, fw=True, sub=True, boiler=True, mindf=False):
    """Terms of item d ranked by a variant of Eq. (5) under the current statistics."""
    terms = eng.terms_of(d)
    x = eng.tfw_of(d) if fw else eng.raw_of(d)
    tf = 1.0 + np.log(x) if sub else x
    df = eng.df[terms]
    s = tf * (np.log((eng.N + 1.0) / (df + 1.0)) + 1.0)
    if boiler:
        s = s * eng.bfac(eng.src[d], terms)
    if mindf:
        s = np.where(df >= 2, s, 0.0)
    o = np.argsort(-s, kind="stable")
    o = o[s[o] > 0]
    return terms[o]


def kw_quality(eng, C, gold_idx, K_list=(5, 10), only=None):
    methods = {
        "TF": lambda d: eng.terms_of(d)[np.argsort(-eng.tfw_of(d), kind="stable")],
        "TextRank": lambda d: textrank(np.concatenate([C.items[d]["title"], C.items[d]["body"]]), 10),
        "TF-IDF": lambda d: score_variant(eng, d, fw=False, sub=False, boiler=False, mindf=False),
        "Proposed": lambda d: score_variant(eng, d),
        "w/o field weights": lambda d: score_variant(eng, d, fw=False),
        "w/o sublinear TF": lambda d: score_variant(eng, d, sub=False),
        "w/o source factor": lambda d: score_variant(eng, d, boiler=False),
        "Maintained (lazy)": lambda d: eng.kw_terms(d),
        "Frozen at insertion": lambda d: eng.kw_initial(d),
    }
    cls = C.vb.cls
    out = {}
    if only is not None:
        methods = {k: v for k, v in methods.items() if k in only}
    for name, f in methods.items():
        P = {k: [] for k in K_list}
        R = {k: [] for k in K_list}
        boil = []
        for d in gold_idx:
            ranked = np.asarray(f(d))
            g = set(C.gold[d].tolist())
            for k in K_list:
                top = set(ranked[:k].tolist())
                hit = len(top & g)
                P[k].append(hit / k)
                R[k].append(hit / len(g))
            top10 = ranked[:10]
            boil.append(np.isin(cls[top10], [G.C_BT, G.C_BS]).mean() if len(top10) else 0.0)
        res = {}
        for k in K_list:
            p, r = float(np.mean(P[k])), float(np.mean(R[k]))
            res[f"P@{k}"], res[f"R@{k}"] = p, r
        res["boiler@10"] = float(np.mean(boil))
        st = C.stype[gold_idx]
        p10, r10 = np.array(P[10]), np.array(R[10])
        res["by_type_P10"] = [float(p10[st == j].mean()) if (st == j).any() else None for j in range(6)]
        res["by_type_R10"] = [float(r10[st == j].mean()) if (st == j).any() else None for j in range(6)]
        out[name] = res
    return out


# ------------------------------------------------------------------ matrices
def csr_rows(rows_t, rows_v, n, V):
    indptr = np.zeros(n + 1, np.int64)
    indptr[1:] = np.cumsum([len(t) for t in rows_t])
    ind = np.concatenate(rows_t).astype(np.int64)
    val = np.concatenate(rows_v).astype(np.float64)
    return sp.csr_matrix((val, ind, indptr), shape=(n, V))


def plain_tfidf(eng):
    """Unit-length plain TF-IDF vectors of all items (raw counts over all fields, Eq. 3, no source factor)."""
    n, V = eng.n_items, eng.V
    idf = np.log((eng.N + 1.0) / (eng.df[:V] + 1.0)) + 1.0
    X = csr_rows([eng.terms_of(d) for d in range(n)], [eng.raw_of(d) for d in range(n)], n, V)
    X = X @ sp.diags(idf)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    X = sp.diags(1.0 / np.maximum(norms, 1e-12)) @ X
    return X.tocsr(), idf


def proposed_tfidf(eng):
    """All terms of each item with the proposed weights (field weights, sublinear TF, IDF, source factor)."""
    n = eng.n_items
    rows_v = [eng.score(d)[1] for d in range(n)]
    X = csr_rows([eng.terms_of(d) for d in range(n)], rows_v, n, eng.V)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    return (sp.diags(1.0 / np.maximum(norms, 1e-12)) @ X).tocsr()


def kw_matrix(eng, binary=False):
    n = eng.n_items
    rows_t = [eng.kw_terms(d) for d in range(n)]
    rows_v = [np.ones(len(t)) for t in rows_t] if binary else [eng.kw_weights(d) for d in range(n)]
    return csr_rows(rows_t, rows_v, n, eng.V)


def assoc_full(eng):
    """The association matrix A as used by the expansion: n_A strongest neighbours of each keyword point."""
    V = eng.V
    rows, cols, vals = [], [], []
    kf = eng.cooc.kf[:V]
    for u in np.flatnonzero(kf >= eng.cfg["c_min"]):
        idx, a = eng.assoc_row(int(u))
        rows.append(np.full(len(idx), u))
        cols.append(idx)
        vals.append(a)
    if not rows:
        return sp.csr_matrix((V, V))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(V, V))


# ------------------------------------------------------------------ related items (Table 4)
def grades_for(C, q):
    g = np.zeros(C.N, np.int8)
    g[C.sub == C.sub[q]] = 1
    if C.event[q] >= 0:
        g[C.event == C.event[q]] = 2
    excl = C.root == C.root[q]
    return g, excl


def ndcg_at(ranked_g, ideal_g, k=10):
    """ideal_g: the grades of the best possible ranking (only its first k entries are used)."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = ((2.0 ** ranked_g[:k] - 1) * disc[: len(ranked_g[:k])]).sum()
    ig = np.asarray(ideal_g)[:k]
    idcg = ((2.0 ** ig - 1) * disc[: len(ig)]).sum()
    return dcg / idcg if idcg > 0 else 0.0


def ideal_top(g, k=10):
    n2 = int((g == 2).sum())
    n1 = int((g == 1).sum())
    return np.array([2.0] * min(k, n2) + [1.0] * max(0, min(k - n2, n1)))


def related_eval(eng, C, q_idx, X, Z, Wk, Bk, A, seed, light=False, X2=None):
    mu = eng.cfg["mu_Q"]
    res = {m: dict(P=[], ndcg=[], erec=[], cost=0.0) for m in
           ["VSM (all terms)", "VSM, proposed weights", "LSA (128 dims)", "Keyword Jaccard", "KP relation, direct",
            "KP relation + association", "Dynamic graph"]}
    ksz = eng.kwn[: eng.n_items].astype(np.int64)
    tops = {}
    q_idx = np.asarray(q_idx)
    for start in range(0, len(q_idx), 100):
        qs = q_idx[start:start + 100]
        if not light:
            t0 = time.perf_counter()
            S = (X @ X[qs].T).toarray()
            res["VSM (all terms)"]["cost"] += time.perf_counter() - t0
            tops["VSM (all terms)"] = S
            t0 = time.perf_counter()
            S = (X2 @ X2[qs].T).toarray()
            res["VSM, proposed weights"]["cost"] += time.perf_counter() - t0
            tops["VSM, proposed weights"] = S
            t0 = time.perf_counter()
            S = Z @ Z[qs].T
            res["LSA (128 dims)"]["cost"] += time.perf_counter() - t0
            tops["LSA (128 dims)"] = S
            t0 = time.perf_counter()
            inter = (Bk @ Bk[qs].T).toarray()
            S = inter / np.maximum(ksz[:, None] + ksz[qs][None, :] - inter, 1)
            res["Keyword Jaccard"]["cost"] += time.perf_counter() - t0
            tops["Keyword Jaccard"] = S
            t0 = time.perf_counter()
            Wq = Wk[qs]
            S = (Wk @ Wq.T).toarray()
            res["KP relation, direct"]["cost"] += time.perf_counter() - t0
            tops["KP relation, direct"] = S
        t0 = time.perf_counter()
        cols = []
        for q in qs:
            sup, vals = eng.expand(eng.kw_terms(q), eng.kw_weights(q), mu)
            v = np.zeros(eng.V)
            v[sup] = vals / np.sqrt((vals * vals).sum())
            cols.append(v)
        Vq = np.array(cols).T
        S = Wk @ Vq
        res["KP relation + association"]["cost"] += time.perf_counter() - t0
        tops["KP relation + association"] = S
        for j, q in enumerate(qs):
            g, excl = grades_for(C, q)
            excl_idx = np.flatnonzero(excl)
            gi = g.copy()
            gi[excl_idx] = 0
            ideal = ideal_top(gi)
            ev_sz = int(((C.event == C.event[q]) & ~excl).sum()) if C.event[q] >= 0 else 0
            for m, S in tops.items():
                col = np.array(S[:, j], dtype=np.float64)
                col[excl_idx] = -np.inf
                top = np.argpartition(-col, 10)[:10]
                top = top[np.argsort(-col[top], kind="stable")]
                top = top[np.isfinite(col[top]) & (col[top] > 0)] if m != "LSA (128 dims)" else top
                rg = g[top].astype(float)
                res[m]["P"].append((rg >= 1).sum() / 10)
                res[m]["ndcg"].append(ndcg_at(rg, ideal))
                if ev_sz > 0:
                    res[m]["erec"].append((rg == 2).sum() / min(10, ev_sz))
            lk = eng.links[q]
            nb = sorted(lk, key=lk.get, reverse=True)
            nb = [x for x in nb if not excl[x]][:10]
            rg = g[np.array(nb, dtype=np.int64)].astype(float) if nb else np.zeros(0)
            res["Dynamic graph"]["P"].append((rg >= 1).sum() / 10)
            res["Dynamic graph"]["ndcg"].append(ndcg_at(rg, ideal))
            if ev_sz > 0:
                res["Dynamic graph"]["erec"].append((rg == 2).sum() / min(10, ev_sz))
    out = {}
    for m, r in res.items():
        if not r["P"]:
            continue
        out[m] = dict(P10=float(np.mean(r["P"])), nDCG10=float(np.mean(r["ndcg"])),
                      EventR10=float(np.mean(r["erec"])), ms_per_query=1000 * r["cost"] / len(q_idx))
    return out


def exact_top_overlap(eng, q_idx, Wk, A):
    """Share of the exact top-10 neighbours under the link relation (over all items) that the graph holds."""
    mu = eng.cfg["mu_L"]
    ov = []
    for q in q_idx:
        sup, vals = eng.expand(eng.kw_terms(q), eng.kw_weights(q), mu)
        v = np.zeros(eng.V)
        v[sup] = vals / np.sqrt((vals * vals).sum())
        s = Wk @ v
        s[q] = -1
        s[s < eng.cfg["theta_r"]] = -1
        top = np.argsort(-s, kind="stable")[:10]
        top = top[s[top] > 0]
        if len(top) == 0:
            continue
        ov.append(len(set(top.tolist()) & set(eng.links[q].keys())) / len(top))
    return float(np.mean(ov))


# ------------------------------------------------------------------ search (Table 6)
class BM25:
    """BM25 over the engine's full-text index (k1 = 1.2, b = 0.75)."""

    def __init__(self, eng):
        self.eng = eng
        self.nnz = int(eng.full.n[: eng.V].sum())

    def search(self, q, topn=1000):
        return self.eng.full.search(q, topn)


class VSM:
    """Cosine similarity of an IDF-weighted query with the plain TF-IDF vectors."""

    def __init__(self, X, idf):
        Xc = X.tocsc()
        self.indptr, self.ind, self.val = Xc.indptr, Xc.indices, Xc.data
        self.idf, self.n = idf, X.shape[0]

    def search(self, q, topn=1000):
        q = np.unique(q)
        w = self.idf[q] / np.sqrt((self.idf[q] ** 2).sum())
        s = np.zeros(self.n)
        for t, x in zip(q, w):
            a, b = self.indptr[t], self.indptr[t + 1]
            s[self.ind[a:b]] += x * self.val[a:b]
        nz = np.flatnonzero(s)
        o = nz[np.argsort(-s[nz], kind="stable")[:topn]]
        return o, s[o]


def make_queries(C, rng, n_ev=100, n_sub=100):
    """Event queries (an event name and a term of its subtopic) and topic queries (one subtopic term)."""
    vb = C.vb
    sub_term_p = G.zipf_p(5, 0.8)

    def surface(t):
        alts = vb.alt_of.get(int(t))
        if alts:
            return int(rng.choice([int(t)] + alts))
        return int(t)
    qs = []
    sizes = np.bincount(C.event[C.event >= 0], minlength=len(C.events))
    cand = np.flatnonzero(sizes >= 8)
    for e in rng.choice(cand, min(n_ev, len(cand)), replace=False):
        ev = C.events[e]
        ti, j = ev["topic"], ev["sub"] % 4
        st = vb.sub_ids[ti][j][rng.choice(5, p=sub_term_p)]
        qs.append(dict(kind="event", terms=[int(rng.choice(ev["ent"])), surface(st)], event=int(e),
                       sub=ev["sub"]))
    for _ in range(n_sub):
        sj = int(rng.integers(0, G.N_SUBS))
        ti, j = sj // 4, sj % 4
        a = rng.choice(5, p=sub_term_p)
        qs.append(dict(kind="sub", terms=[surface(vb.sub_ids[ti][j][a])], sub=sj))
    return qs


def search_eval(eng, C, queries, bm, vsm):
    """Event queries: P@10, graded nDCG@10 and recall of the event in the top 100; topic queries (one
    term): P@10, R-precision and the share of the subtopic's items that contain the query term."""
    methods = ["BM25", "VSM", "KP index", "KP + association", "KP + association + links", "Hybrid (RRF)"]
    res = {k: {m: dict(P=[], ndcg=[], R=[], t=[]) for m in methods} for k in ("event", "sub")}
    sub_size = np.bincount(C.sub, minlength=G.N_SUBS)
    contain = []
    for q in queries:
        terms = np.array(q["terms"], dtype=np.int64)
        g = np.zeros(C.N, np.int8)
        if q["kind"] == "event":
            g[C.sub == q["sub"]] = 1
            g[C.event == q["event"]] = 2
            nrel = int((C.event == q["event"]).sum())
            topn = 1000
        else:
            g[C.sub == q["sub"]] = 1
            nrel = int(sub_size[q["sub"]])
            topn = max(1000, nrel)
            rel = np.flatnonzero(g == 1)
            contain.append(np.mean([np.isin(terms, eng.terms_of(i)).any() for i in rel]))
        out, times = {}, {}
        t0 = time.perf_counter()
        out["BM25"] = bm.search(terms, topn)[0]
        times["BM25"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        out["VSM"] = vsm.search(terms, topn)[0]
        times["VSM"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        out["KP index"] = eng.graph_search(terms, mu=0.0, prop=False, topn=topn)[0]
        times["KP index"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        out["KP + association"] = eng.graph_search(terms, prop=False, topn=topn)[0]
        times["KP + association"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        out["KP + association + links"] = eng.graph_search(terms, topn=topn)[0]
        times["KP + association + links"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        out["Hybrid (RRF)"] = rrf([bm.search(terms, topn)[0], eng.graph_search(terms, topn=topn)[0]], topn=topn)
        times["Hybrid (RRF)"] = time.perf_counter() - t0
        ideal = ideal_top(g)
        for m in methods:
            o = out[m]
            rg = g[o[:10]].astype(float)
            r = res[q["kind"]][m]
            r["P"].append((rg >= 1).sum() / 10)
            r["ndcg"].append(ndcg_at(rg, ideal))
            if q["kind"] == "event":
                r["R"].append((g[o[:100]] == 2).sum() / nrel)
            else:
                r["R"].append((g[o[:nrel]] == 1).sum() / nrel)          # R-precision
            r["t"].append(times[m])
    out = {}
    for k, rm in res.items():
        out[k] = {m: dict(P10=float(np.mean(r["P"])), nDCG10=float(np.mean(r["ndcg"])), R=float(np.mean(r["R"])),
                          ms=1000 * float(np.mean(r["t"])), ms95=1000 * float(np.percentile(r["t"], 95)))
                  for m, r in rm.items()}
    out["sub_contain"] = float(np.mean(contain))
    return out


# ------------------------------------------------------------------ duplicates (Table 7)
def simhash(eng, C, seed):
    """64-bit SimHash of the body with TF-IDF feature weights."""
    rng = np.random.default_rng(seed + 77)
    H = rng.integers(0, 2, size=(eng.V, 64), dtype=np.int8) * 2 - 1
    fps = np.zeros(C.N, np.uint64)
    pw = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    idf = np.log((eng.N + 1.0) / (eng.df[: eng.V] + 1.0)) + 1.0
    for i, it in enumerate(C.items):
        u, c = np.unique(it["body"], return_counts=True)
        v = (H[u] * (c * idf[u])[:, None]).sum(0)
        fps[i] = np.bitwise_or.reduce(pw[v > 0]) if (v > 0).any() else np.uint64(0)
    return fps


def dedup_eval(eng, C, seed):
    n = C.N
    true = C.dup_of >= 0
    preds = {}
    preds["Proposed (graph gate + check)"] = eng.dup[:n].copy()
    seen, pe = {}, np.full(n, -1)                       # exact hash of the body
    for i, it in enumerate(C.items):
        h = hash(it["body"].tobytes())
        if h in seen:
            pe[i] = seen[h]
        else:
            seen[h] = i
    preds["Exact hash"] = pe
    fps = simhash(eng, C, seed)
    ps = np.full(n, -1)
    t0 = time.perf_counter()
    for i in range(1, n):
        x = np.bitwise_count(fps[:i] ^ fps[i])
        j = int(np.argmin(x[::-1]))
        j = i - 1 - j
        if x[j] <= 3:
            ps[i] = j
    t_sim = time.perf_counter() - t0
    preds["SimHash (k = 3)"] = ps
    body_len = np.array([len(it["body"]) for it in C.items])
    out = {}
    for m, p in preds.items():
        pr = p >= 0
        correct = pr & (C.root[np.maximum(p, 0)] == C.root)
        prec = correct.sum() / max(1, pr.sum())
        rec = (correct & true).sum() / true.sum()
        stored = body_len.copy().astype(float)
        for i in np.flatnonzero(correct | pr):
            a, b = C.items[i]["body"], C.items[int(p[i])]["body"]
            ua, ca = np.unique(a, return_counts=True)
            ub, cb = np.unique(b, return_counts=True)
            common, ia, ib = np.intersect1d(ua, ub, return_indices=True)
            stored[i] = len(a) - np.minimum(ca[ia], cb[ib]).sum()
        out[m] = dict(P=float(prec), R=float(rec), flagged=int(pr.sum()),
                      saved=float(1 - stored.sum() / body_len.sum()))
    out["_true"] = int(true.sum())
    out["_t_simhash_s"] = t_sim
    return out


# ------------------------------------------------------------------ storage placement (Fig. 7(a))
def blocks(C, part, B):
    n = C.N
    slot = np.zeros(n, np.int64)
    cnt = {}
    for i in range(n):
        p = int(part[i])
        k = cnt.get(p, 0)
        slot[i] = k
        cnt[p] = k + 1
    return np.array(part, dtype=np.int64) * 10_000_000 + slot // B


def storage_eval(eng, C, q_idx, rng):
    B = eng.cfg["block"]
    lay = {"Arrival order": np.arange(C.N) // B,
           "By source": blocks(C, C.src, B),
           "By keyword community": blocks(C, eng.part[: C.N], B)}
    rel = []
    for q in q_idx:
        lk = eng.links[q]
        nb = sorted(lk, key=lk.get, reverse=True)[:10]
        rel.append(np.array([q] + nb, dtype=np.int64))
    sub_req = []
    for _ in range(200):
        sj = int(rng.integers(0, G.N_SUBS))
        d0 = int(rng.integers(0, int(C.day.max()) - 30))
        m = np.flatnonzero((C.sub == sj) & (C.day >= d0) & (C.day < d0 + 30))
        if len(m):
            sub_req.append(m)
    day_req = [np.flatnonzero(C.day == d) for d in rng.choice(int(C.day.max()) + 1, 100, replace=False)]
    out = {}
    for name, blk in lay.items():
        out[name] = dict(related=float(np.mean([len(np.unique(blk[r])) for r in rel])),
                         related_items=float(np.mean([len(r) for r in rel])),
                         subtopic=float(np.mean([len(np.unique(blk[r])) for r in sub_req])),
                         subtopic_items=float(np.mean([len(r) for r in sub_req])),
                         day=float(np.mean([len(np.unique(blk[r])) for r in day_req])),
                         day_items=float(np.mean([len(r) for r in day_req])))
    part = eng.part[: C.N]
    out["misc_share"] = float((part < 0).mean())
    out["n_partitions"] = int(len(np.unique(part[part >= 0])))
    return out


def nmi(a, b):
    from sklearn.metrics import normalized_mutual_info_score
    return float(normalized_mutual_info_score(a, b))
