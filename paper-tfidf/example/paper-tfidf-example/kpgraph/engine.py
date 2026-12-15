"""The dynamic data link graph of Sections 4 and 5 of the paper.

KPGraph keeps the corpus statistics, the keyword points of every item (Eqs. 1-6), the co-occurrence
counts behind the keyword associations (Eq. 7), the keyword postings and the data links (Eqs. 8-9), and
maintains them while items arrive: drift-triggered lazy refresh (Eqs. 10-11), duplicate merging
(Eq. 12), keyword communities and storage placement (Eqs. 13-14), and search (Eqs. 15-16).
Algorithm 1 of the paper is insert() for every item followed by end_of_day() for every day.

Terms, sources and items are added as they appear, so the same engine serves a replay with a known
vocabulary and a live collection whose vocabulary grows.
"""
import time

import numpy as np

from .arrays import Postings, Ragged, grow, grow2
from .config import DEFAULT
from .cooc import Cooc
from .fulltext import FullText
from .terms import TermDict


class Changes:
    """What changed since the last flush to the database (kept only when tracking is on)."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.new_items = []      # ids of inserted items
        self.items = set()       # ids whose keyword set, boundary scores, partition or duplicate changed
        self.links = set()       # ids whose stored link list changed
        self.terms = set()       # term ids whose df, n(t), reference IDF or label changed
        self.pairs = set()       # (t, u) with t < u whose co-occurrence count changed
        self.deleted = []        # ids of deleted items
        self.promoted = []       # (repost that became an original, deleted original)

    def empty(self):
        return not (self.new_items or self.items or self.links or self.terms or self.pairs or self.deleted)


class KPGraph:
    def __init__(self, cfg=None, seed=0, vocab=(), keep_initial=False, track=False):
        self.cfg = dict(DEFAULT, **(cfg or {}))
        unknown = set(self.cfg) - set(DEFAULT)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")
        c = self.cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed + 991)          # label propagation
        self.keep_initial = keep_initial                      # keep the keyword sets from insertion
        self.track = track
        self.ch = Changes()
        self.vocab = TermDict()
        self.V = 0                                            # terms known
        self.N = 0                                            # items in the collection
        self.n_items = 0                                      # item ids handed out (deleted ones included)
        self.S = 0                                            # sources
        self.sources = []                                     # [{key, name, type}]
        self._src_index = {}
        # per term
        self.df = np.zeros(0, np.int64)                       # df(t)
        self.idf_ref = np.zeros(0)                            # idf_ref(t) of Eq. (10)
        self.lab_raw = np.zeros(0, np.int64)                  # label propagation state
        self.label = np.zeros(0, np.int64)                    # community label l(t), -1 if none
        self.cooc = Cooc()                                    # n(t) and n(t,u)
        self.pk = Postings()                                  # keyword postings: (item, w(t,item))
        self.pa = Postings()                                  # postings of all terms with tf(t,item)
        self.full = FullText(c["bm25_k1"], c["bm25_b"])       # full-text index for BM25
        # per source
        self.Ns = np.zeros(0, np.int64)                       # N_s
        self.dfs = np.zeros((0, 0), np.int64)                 # df_s(t)
        self.b_ref = np.ones((0, 0))                          # b_s(t) at its last refresh
        # per item
        self.r_terms = Ragged(np.int32)                       # distinct terms, ascending
        self.r_tfw = Ragged(np.float64)                       # field-weighted counts x(t,d), Eq. (1)
        self.r_raw = Ragged(np.int32)                         # raw counts
        self.r_body = Ragged(np.int32)                        # distinct body terms
        K = c["K"]
        self.src = np.zeros(0, np.int32)
        self.day = np.zeros(0, np.int32)
        self.time = np.zeros(0)
        self.kwt = np.zeros((0, K), np.int32)                 # keyword points K_d
        self.kww = np.zeros((0, K))                           # their weights w(t,d)
        self.kwn = np.zeros(0, np.int16)
        self.kw0t = np.zeros((0, K), np.int32)                # keyword points at insertion
        self.kw0n = np.zeros(0, np.int16)
        self.sK = np.zeros(0)                                 # s_K(d) at the last examination
        self.sK1 = np.zeros(0)                                # s_K+1(d)
        self.part = np.zeros(0, np.int64)                     # storage partition p(d), -1 = general
        self.slot = np.zeros(0, np.int64)                     # position of d in its partition
        self.dup = np.zeros(0, np.int64)                      # original of a near-duplicate, else -1
        self.alive = np.zeros(0, bool)
        self.ins_time = np.zeros(0)
        self.links = []                                       # item -> {item: relation}
        self.part_count = {}
        self.acache = {}                                      # association rows used for linking, per day
        self.qcache = {}                                      # ... used by search, kept apart so that
                                                              # queries cannot change the links
        self.pending = []                                     # items of the day, for the full-text step
        self.days_closed = 0                                  # end_of_day() has run for days < this
        self._ins_acc = 0.0
        self._ins_cnt = 0
        self.stats = dict(day=[], day_items=[], day_ins=[], day_maint=[], day_recheck=[], day_changed=[],
                          day_drift=[], day_N=[], lpa_time=[])
        if vocab:
            self.add_terms(vocab)

    # ------------------------------------------------------------------ terms, sources, items
    def add_terms(self, words):
        ids = self.vocab.ids(words)
        self._ensure_terms()
        return ids

    def _ensure_terms(self):
        V = len(self.vocab)
        if V == self.V:
            return
        self.df = grow(self.df, V)
        self.idf_ref = grow(self.idf_ref, V, np.nan)
        self.lab_raw = grow(self.lab_raw, V, -1)
        self.label = grow(self.label, V, -1)
        self.cooc.ensure(V)
        self.pk.ensure(V)
        self.pa.ensure(V)
        self.full.ensure(V)
        self.dfs = grow2(self.dfs, max(self.S, 1), V, 0)
        self.b_ref = grow2(self.b_ref, max(self.S, 1), V, 1.0)
        self.V = V

    def add_source(self, key, name=None, stype=None):
        """Register a source; returns its index (an existing key returns its index)."""
        if key in self._src_index:
            return self._src_index[key]
        s = self.S
        self._src_index[key] = s
        self.sources.append(dict(key=key, name=name or str(key), type=stype or ""))
        self.S += 1
        self.Ns = grow(self.Ns, self.S)
        self.dfs = grow2(self.dfs, self.S, max(self.V, 1), 0)
        self.b_ref = grow2(self.b_ref, self.S, max(self.V, 1), 1.0)
        return s

    _ITEM_ARRAYS = ("src", "day", "time", "kwt", "kww", "kwn", "kw0t", "kw0n", "sK", "sK1", "part", "slot", "dup",
                    "alive", "ins_time")
    _TERM_ARRAYS = ("df", "idf_ref", "lab_raw", "label")

    def __getstate__(self):
        """State for a snapshot: the arrays cut to the items, terms and sources in use."""
        st = self.__dict__.copy()
        n, V, S = self.n_items, self.V, self.S
        for k in self._ITEM_ARRAYS:
            st[k] = st[k][:n].copy()
        for k in self._TERM_ARRAYS:
            st[k] = st[k][:V].copy()
        st["Ns"] = self.Ns[:S].copy()
        st["dfs"] = self.dfs[: max(S, 1), :V].copy()
        st["b_ref"] = self.b_ref[: max(S, 1), :V].copy()
        st["qcache"] = {}
        st["full"] = st["pa"] = None                  # derived from the items: rebuilt on loading
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self.__dict__.setdefault("qcache", {})
        self._rebuild_postings()

    @staticmethod
    def _fill(ids_out, vals_out, counts, terms, items, vals, dtype):
        """Per-term postings from (term, item, value) triples given in item order."""
        if len(terms) == 0:
            return
        o = np.argsort(terms, kind="stable")
        terms, items, vals = terms[o], items[o], vals[o]
        cut = np.flatnonzero(np.diff(terms)) + 1
        for a, b in zip(np.r_[0, cut].tolist(), np.r_[cut, len(terms)].tolist()):
            t = int(terms[a])
            ids_out[t] = items[a:b].astype(np.int32)
            vals_out[t] = vals[a:b].astype(dtype)
            counts[t] = b - a

    def _rebuild_postings(self):
        """Rebuild the full-text index and the postings of all terms from the items, in the order in
        which the stream built them: items in arrival order, the items of the open day only in the
        full-text index."""
        c = self.cfg
        V, n = self.V, self.n_items
        terms, off = self.r_terms.flat_view()
        owner = np.repeat(np.arange(n), np.diff(off))
        alive = self.alive[:n][owner]
        raw, _ = self.r_raw.flat_view()
        self.full = FullText(c["bm25_k1"], c["bm25_b"])
        self.full.ensure(V)
        self._fill(self.full.ids, self.full.tf, self.full.n, terms[alive], owner[alive], raw[alive], np.int32)
        self.full.dl = np.bincount(owner, weights=raw.astype(np.float64), minlength=n)
        self.full.alive = self.alive[:n].copy()
        self.full.n_items, self.full.n_docs = n, int(self.full.alive.sum())
        open_day = np.zeros(n, bool)
        open_day[np.asarray(self.pending, dtype=np.int64)] = True
        m = alive & ~open_day[owner]
        tfw, _ = self.r_tfw.flat_view()
        tf = 1.0 + np.log(tfw[m]) if c["sublinear"] else tfw[m]
        self.pa = Postings()
        self.pa.ensure(V)
        self._fill(self.pa.ids, self.pa.w, self.pa.n, terms[m], owner[m], tf, np.float32)

    def source_index(self, key):
        return self._src_index.get(key)

    def _ensure_items(self, n):
        if n <= len(self.src):
            return
        K = self.cfg["K"]
        self.src = grow(self.src, n)
        self.day = grow(self.day, n)
        self.time = grow(self.time, n)
        self.kwt = grow(self.kwt, n)
        self.kww = grow(self.kww, n)
        self.kwn = grow(self.kwn, n)
        if self.keep_initial:
            self.kw0t = grow(self.kw0t, n)
            self.kw0n = grow(self.kw0n, n)
        self.sK = grow(self.sK, n)
        self.sK1 = grow(self.sK1, n)
        self.part = grow(self.part, n, -1)
        self.slot = grow(self.slot, n)
        self.dup = grow(self.dup, n, -1)
        self.alive = grow(self.alive, n)
        self.ins_time = grow(self.ins_time, n)
        assert self.kwt.shape[1] == K

    def vectors(self, title, tags, body):
        """Distinct terms of an item with their field-weighted counts x(t,d) of Eq. (1), their raw
        counts, and the distinct terms of the body."""
        c = self.cfg
        tt = np.concatenate([title, tags, body])
        wt = np.concatenate([np.full(len(title), c["a_title"]), np.full(len(tags), c["a_tags"]),
                             np.full(len(body), c["a_body"])])
        u, inv = np.unique(tt, return_inverse=True)
        tfw = np.bincount(inv, weights=wt).astype(np.float64)
        raw = np.bincount(inv).astype(np.float64)
        return u.astype(np.int64), tfw, raw, np.unique(body).astype(np.int64)

    # per-item accessors
    def terms_of(self, d):
        return self.r_terms[d]

    def tfw_of(self, d):
        return self.r_tfw[d]

    def raw_of(self, d):
        return self.r_raw[d].astype(np.float64)

    def body_of(self, d):
        return self.r_body[d]

    def tf_of(self, d):
        x = self.r_tfw[d]
        return 1.0 + np.log(x) if self.cfg["sublinear"] else x

    def kw_terms(self, d):
        return self.kwt[d, : self.kwn[d]]

    def kw_weights(self, d):
        return self.kww[d, : self.kwn[d]]

    def kw_initial(self, d):
        return self.kw0t[d, : self.kw0n[d]]

    # ------------------------------------------------------------------ scoring, Eqs. (2)-(5)
    def bfac(self, src, terms):
        """Source factor b_s(t) of Eq. (4) for the terms of one source."""
        c = self.cfg
        if not c["boiler"] or self.Ns[src] < c["min_src"]:
            return np.ones(len(terms))
        dfs = self.dfs[src, terms]
        cov = dfs / self.Ns[src]
        rho = dfs / np.maximum(self.df[terms], 1)
        return 1.0 - rho ** 2 * np.minimum(1.0, cov / c["theta_b"])

    def idf(self, terms):
        """Eq. (3)."""
        return np.log((self.N + 1.0) / (self.df[terms] + 1.0)) + 1.0

    def score(self, d):
        """Scores s(t,d) of Eq. (5) for the distinct terms of item d, with the current statistics."""
        c = self.cfg
        terms = self.r_terms[d]
        s = self.tf_of(d) * self.idf(terms) * self.bfac(self.src[d], terms)
        if c["min_df"] > 1:
            s = np.where(self.df[terms] >= c["min_df"], s, 0.0)
        return terms, s

    def topk(self, terms, s):
        """Eq. (6): the K best terms with a positive score, their unit-length weights, s_K and s_K+1."""
        K = self.cfg["K"]
        o = np.argsort(-s, kind="stable")[: K + 1]
        o = o[s[o] > 0]
        idx = o[:K]
        w = s[idx]
        sk = w[-1] if len(idx) == K else 0.0
        sk1 = s[o[K]] if len(o) > K else 0.0
        if len(w):
            w = w / np.sqrt((w * w).sum())
        return terms[idx], w, sk, sk1

    # ------------------------------------------------------------------ associations, Eq. (7)
    def assoc_rows(self, kt):
        """The n_A strongest associations (NPMI, Eq. 7) of each keyword point in kt, as
        (row index into kt, column term, value) triples."""
        c = self.cfg
        kt = np.asarray(kt, dtype=np.int64)
        N = float(max(self.N, 1))
        kf = self.cooc.kf
        rs, cs, ns = [], [], []
        for i, t in enumerate(kt.tolist()):
            col, cnt = self.cooc.row(t)
            m = cnt >= c["c_min"]
            if m.any():
                rs.append(np.full(int(m.sum()), i, np.int64))
                cs.append(col[m])
                ns.append(cnt[m])
        if not rs:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        r = np.concatenate(rs)
        col = np.concatenate(cs)
        nuv = np.concatenate(ns).astype(np.float64)
        nu = kf[kt][r].astype(np.float64)
        nv = kf[col].astype(np.float64)
        npmi = np.log(nuv * N / (nu * nv)) / np.maximum(-np.log(nuv / N), 1e-9)
        ok = npmi >= c["theta_a"]
        r, col, npmi = r[ok], col[ok], npmi[ok]
        o = np.lexsort((-npmi, r))
        r, col, npmi = r[o], col[o], npmi[o]
        if len(r):
            first = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
            rank = np.arange(len(r)) - np.repeat(first, np.diff(np.r_[first, len(r)]))
            m = rank < c["A"]
            r, col, npmi = r[m], col[m], npmi[m]
        return r, col, npmi

    def assoc_get(self, kt, cache=None):
        """Rows of the association matrix A for the keyword points kt, cached for the day (in the
        linking cache unless another is given)."""
        cache = self.acache if cache is None else cache
        miss = [t for t in kt if t not in cache]
        if miss:
            r, col, val = self.assoc_rows(miss)
            cnt = np.bincount(r, minlength=len(miss))
            cut = np.r_[0, np.cumsum(cnt)]
            for i, t in enumerate(miss):
                cache[t] = (col[cut[i]:cut[i + 1]], val[cut[i]:cut[i + 1]])
        return [cache[t] for t in kt]

    def assoc_row(self, u):
        return self.assoc_get([int(u)])[0]

    def expand(self, kt, kw, mu=None):
        """The expanded keyword vector w + mu A^T w of Eq. (8), pruned to n_E entries outside kt;
        returns its support and values."""
        c = self.cfg
        mu = c["mu_L"] if mu is None else mu
        if mu == 0 or len(kt) == 0:                     # the plain keyword vector
            o = np.argsort(kt, kind="stable")
            ok = kw[o] != 0
            return kt[o][ok].astype(np.int64), kw[o][ok]
        v = np.zeros(self.V)
        v[kt] = kw
        ex = np.zeros(self.V)
        for (idx, a), wu in zip(self.assoc_get(kt.tolist()), kw.tolist()):
            ex[idx] += mu * wu * a
        v[kt] += ex[kt]
        ex[kt] = 0.0
        nz = np.flatnonzero(ex)
        if len(nz) > c["E"]:
            nz = nz[np.argpartition(-ex[nz], c["E"])[: c["E"]]]
        v[nz] += ex[nz]
        sup = np.flatnonzero(v)
        return sup, v[sup]

    # ------------------------------------------------------------------ candidates and links, Eqs. (8)-(9)
    def candidates(self, sup, vals, d, kt=None, kw=None, P=None):
        """Relation of item d with the items in the recent postings of the entries of its (expanded)
        keyword vector, Eq. (9); with kt/kw also the direct relation r_0 through its own keyword points.
        Returns (candidate ids, relations, direct relations)."""
        c = self.cfg
        P = c["P"] if P is None else P
        ids_l, w_l, dw_l = [], [], []
        hub = c["hub"] * self.N
        kf = self.cooc.kf
        own = {} if kt is None else dict(zip(kt.tolist(), kw.tolist()))
        for t, x in zip(sup.tolist(), vals.tolist()):
            last = c["P_hub"] if (self.N > c["hub_after"] and kf[t] > hub) else P
            ids, w = self.pk.get(t, last)
            if len(ids):
                ids_l.append(ids)
                w_l.append(w * x)
                dw_l.append(w * own.get(t, 0.0))
        if not ids_l:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        ids = np.concatenate(ids_l)
        w = np.concatenate(w_l)
        r = np.bincount(ids, weights=w, minlength=d + 1)
        r[d] = 0.0
        cand = np.flatnonzero(r > 0)
        rd = (np.bincount(ids, weights=np.concatenate(dw_l), minlength=len(r))[cand] if own
              else np.zeros(len(cand)))
        return cand, r[cand] / np.sqrt((vals * vals).sum()), rd

    def _add_link(self, a, b, x):
        """Item a links to b; b keeps the link if it has room or the link beats its weakest one."""
        c = self.cfg
        la = self.links[a]
        la[b] = max(la.get(b, 0.0), x)
        lb = self.links[b]
        if a in lb:
            lb[a] = max(lb[a], x)
        elif len(lb) < c["L_max"]:
            lb[a] = x
        else:
            mn = min(lb, key=lb.get)
            if lb[mn] < x:
                del lb[mn]
                lb[a] = x
        if self.track:
            self.ch.links.add(a)
            self.ch.links.add(b)

    def make_links(self, d, cand, rr):
        """Link d to its L strongest candidates with a relation of at least theta_r."""
        c = self.cfg
        m = rr >= c["theta_r"]
        cand, rr = cand[m], rr[m]
        if len(cand) > c["L"]:
            top = np.argpartition(-rr, c["L"])[: c["L"]]
            cand, rr = cand[top], rr[top]
        for j, x in zip(cand.tolist(), rr.tolist()):
            self._add_link(d, j, x)

    def direct_rel(self, a, b):
        """r_0(a, b): the cosine of the keyword vectors of two items."""
        ka, kb = self.kw_terms(a), self.kw_terms(b)
        _, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
        return float((self.kw_weights(a)[ia] * self.kw_weights(b)[ib]).sum())

    def link_relation(self, a, b):
        """The relation of Eq. (8) with mu_L between two stored items."""
        if self.cfg["mu_L"] == 0:
            return self.direct_rel(a, b)
        sup, vals = self.expand(self.kw_terms(a), self.kw_weights(a))
        wb = dict(zip(self.kw_terms(b).tolist(), self.kw_weights(b).tolist()))
        num = sum(v * wb.get(t, 0.0) for t, v in zip(sup.tolist(), vals.tolist()))
        return float(num / np.sqrt((vals * vals).sum()))

    # ------------------------------------------------------------------ duplicates, Eq. (12)
    def filtered_body(self, d):
        """B_d: the distinct body words of d without its template terms."""
        bt = self.r_body[d]
        return bt[self.bfac(self.src[d], bt) >= self.cfg["tmpl_b"]]

    def check_dup(self, d, cand, rd):
        """Eq. (12): d is a near-duplicate of the candidate j* with the largest direct relation if
        r_0(d, j*) >= theta_dup and the template-free bodies have a Jaccard similarity >= theta_J."""
        c = self.cfg
        if len(cand) == 0:
            return
        k = int(np.argmax(rd))
        if rd[k] < c["theta_dup"]:
            return
        j = int(cand[k])
        a, b = self.filtered_body(d), self.filtered_body(j)
        inter = len(np.intersect1d(a, b, assume_unique=True))
        jac = inter / max(1, len(a) + len(b) - inter)
        if jac >= c["jac_dup"]:
            self.dup[d] = self.dup[j] if self.dup[j] >= 0 else j

    # ------------------------------------------------------------------ insertion, Algorithm 1 lines 2-9
    def insert(self, src, title, tags, body, day=0, t=0.0):
        """Insert an item given as arrays of term ids per field; returns its id."""
        t0 = time.perf_counter()
        d = self.n_items
        self._ensure_items(d + 1)
        terms, tfw, raw, body_terms = self.vectors(title, tags, body)
        self.r_terms.append(terms)
        self.r_tfw.append(tfw)
        self.r_raw.append(raw)
        self.r_body.append(body_terms)
        self.n_items = d + 1
        self.src[d] = src
        self.day[d] = day
        self.time[d] = t
        self.alive[d] = True
        self.links.append({})
        terms = self.r_terms[d]
        s = src
        self.df[terms] += 1
        self.dfs[s, terms] += 1
        self.N += 1
        self.Ns[s] += 1
        self.pending.append(d)
        new = np.isnan(self.idf_ref[terms])
        if new.any():                                   # reference IDF of a term seen for the first time
            tn = terms[new]
            self.idf_ref[tn] = np.log((self.N + 1.0) / (self.df[tn] + 1.0)) + 1.0
        terms, sc = self.score(d)
        kt, kw, sk, sk1 = self.topk(terms, sc)
        n = len(kt)
        self.kwt[d, :n] = kt
        self.kww[d, :n] = kw
        self.kwn[d] = n
        if self.keep_initial:
            self.kw0t[d, :n] = kt
            self.kw0n[d] = n
        self.sK[d], self.sK1[d] = sk, sk1
        sup, vals = self.expand(kt, kw)
        cand, rr, rd = self.candidates(sup, vals, d, kt, kw)
        for tt, w in zip(kt.tolist(), kw.tolist()):
            self.pk.append(tt, d, w)
        if n:
            self.cooc.add(kt, 1)
        self.make_links(d, cand, rr)
        self.check_dup(d, cand, rd)
        lab = self.label[kt]                            # placement: dominant community, Eq. (14)
        ok = lab >= 0
        if ok.any():
            u, inv = np.unique(lab[ok], return_inverse=True)
            self.part[d] = u[np.argmax(np.bincount(inv, weights=kw[ok]))]
        p = int(self.part[d])
        self.slot[d] = self.part_count.get(p, 0)
        self.part_count[p] = self.slot[d] + 1
        self.full.add(d, terms, self.r_raw[d])
        if self.track:
            ch = self.ch
            ch.new_items.append(d)
            ch.terms.update(terms.tolist())
            self._track_pairs(kt)
        dt = time.perf_counter() - t0
        self.ins_time[d] = dt
        self._ins_acc += dt
        self._ins_cnt += 1
        return d

    def insert_words(self, src, title=(), tags=(), body=(), day=0, t=0.0):
        """Insert an item given as lists of segmented words per field."""
        ids = [self.vocab.ids(f) for f in (title, tags, body)]
        self._ensure_terms()
        return self.insert(src, *ids, day=day, t=t)

    def _track_pairs(self, kt):
        ks = sorted(int(t) for t in kt)
        pairs = self.ch.pairs
        for i, t in enumerate(ks):
            for u in ks[i + 1:]:
                pairs.add((t, u))

    # ------------------------------------------------------------------ lazy refresh, Eqs. (10)-(11)
    def _posting_pos(self, t, d):
        ids, _ = self.pk.get(t)
        pos = np.flatnonzero(ids == d)
        return pos[-1] if len(pos) else -1

    def recheck(self, d):
        """Score item d again with the current statistics. If its keyword set changes, update its
        postings and co-occurrence counts and re-weight its links by Eq. (8); returns whether it changed."""
        terms, sc = self.score(d)
        kt, kw, sk, sk1 = self.topk(terms, sc)
        old = self.kw_terms(d).copy()
        oldset = set(old.tolist())
        newset = set(kt.tolist())
        same = oldset == newset
        for t in oldset - newset:                       # tombstone keyword points that left the set
            p = self._posting_pos(t, d)
            if p >= 0:
                self.pk.w[t][p] = 0.0
        for t, w in zip(kt.tolist(), kw.tolist()):
            if t in oldset:
                p = self._posting_pos(t, d)
                if p >= 0:
                    self.pk.w[t][p] = w
            else:
                self.pk.append(t, d, w)
        if not same:
            if len(old):
                self.cooc.add(old, -1)
            if len(kt):
                self.cooc.add(kt, 1)
        n = len(kt)
        self.kwt[d, :n] = kt
        self.kww[d, :n] = kw
        self.kwn[d] = n
        self.sK[d], self.sK1[d] = sk, sk1
        if self.track:
            self.ch.items.add(d)
            if not same:
                self.ch.terms.update(oldset | newset)
                self._track_pairs(old)
                self._track_pairs(kt)
        if not same:                                    # re-weight the existing links of d
            lk = self.links[d]
            for j in list(lk):
                r = self.link_relation(d, j)
                if r >= self.cfg["theta_r"]:
                    lk[j] = r
                    if d in self.links[j]:
                        self.links[j][d] = r
                else:
                    del lk[j]
                    self.links[j].pop(d, None)
                if self.track:
                    self.ch.links.add(j)
            if self.track:
                self.ch.links.add(d)
        return not same

    def bfac_items(self, ids, t):
        """Source factor of term t in the items ids, each with its own source."""
        c = self.cfg
        if not c["boiler"]:
            return np.ones(len(ids))
        ss = self.src[ids]
        dfs = self.dfs[ss, t]
        cov = dfs / np.maximum(self.Ns[ss], 1)
        rho = dfs / max(self.df[t], 1)
        return np.where(self.Ns[ss] >= c["min_src"], 1.0 - rho ** 2 * np.minimum(1.0, cov / c["theta_b"]), 1.0)

    def affected(self, t, idf_t, src=None):
        """The boundary test of Eq. (11): the items whose keyword set can change when term t takes the
        IDF idf_t. A keyword point can leave the set if its new score falls below s_K+1(d); another term
        can enter if its new score exceeds s_K(d). Evaluated over the postings of t only."""
        c = self.cfg
        ids, tfv = self.pa.get(t)
        if src is not None:
            m = self.src[ids] == src
            ids, tfv = ids[m], tfv[m]
        if len(ids) == 0:
            return ids
        ki, kw = self.pk.get(t)
        is_kw = np.isin(ids, ki[kw > 0])
        if self.df[t] < c["min_df"]:
            est = np.zeros(len(ids))
        else:
            est = tfv * idf_t * self.bfac_items(ids, t)
        return ids[(is_kw & (est < self.sK1[ids])) | (~is_kw & (est > self.sK[ids]))]

    def end_of_day(self, day):
        """Algorithm 1 lines 10-16: full-text postings of the day's items, drift-triggered lazy refresh
        and, on the days it runs, label propagation."""
        c = self.cfg
        t0 = time.perf_counter()
        if self.pending:
            ids = np.array(self.pending, dtype=np.int64)
            tt = np.concatenate([self.r_terms[i] for i in ids])
            vv = np.concatenate([self.tf_of(i) for i in ids])
            ii = np.concatenate([np.full(len(self.r_terms[i]), i) for i in ids])
            o = np.argsort(tt, kind="stable")
            tt, ii, vv = tt[o], ii[o], vv[o]
            cut = np.flatnonzero(np.diff(tt)) + 1
            for a, b in zip(np.r_[0, cut], np.r_[cut, len(tt)]):
                self.pa.extend(int(tt[a]), ii[a:b], vv[a:b])
        self.acache, self.qcache = {}, {}
        n_re = n_ch = n_drift = 0
        V = self.V
        if c["refresh"] and V:
            df = self.df[:V]
            seen = df > 0
            idf_now = np.log((self.N + 1.0) / (df + 1.0)) + 1.0
            drift = np.flatnonzero(seen & (np.abs(idf_now - self.idf_ref[:V]) > c["eps"]))      # Eq. (10)
            n_drift = len(drift)
            self.idf_ref[drift] = idf_now[drift]
            if self.track:
                self.ch.terms.update(drift.tolist())
            todo = [self.affected(int(t), idf_now[t]) for t in drift]                          # Eq. (11)
            for s in range(self.S):                       # drift of the source factor
                if not c["boiler"] or self.Ns[s] < c["min_src"]:
                    continue
                dfs = self.dfs[s, :V]
                b_now = 1.0 - (dfs / np.maximum(df, 1)) ** 2 * np.minimum(1.0, dfs / self.Ns[s] / c["theta_b"])
                ch = np.flatnonzero(np.abs(b_now - self.b_ref[s, :V]) > c["eps_b"])
                if len(ch):
                    self.b_ref[s, ch] = b_now[ch]
                    for t in ch.tolist():
                        todo.append(self.affected(t, idf_now[t], src=s))
            if todo:
                re = np.unique(np.concatenate(todo))
                for d in re.tolist():
                    n_re += 1
                    n_ch += self.recheck(d)
        self.pending = []
        tl = 0.0
        if day < c["lpa_first"] or day % c["lpa_every"] == c["lpa_every"] - 1:
            t1 = time.perf_counter()
            self.lpa()
            tl = time.perf_counter() - t1
        st = self.stats
        st["day"].append(int(day))
        st["day_items"].append(self._ins_cnt)
        st["day_ins"].append(self._ins_acc)
        st["day_maint"].append(time.perf_counter() - t0)
        st["day_recheck"].append(n_re)
        st["day_changed"].append(n_ch)
        st["day_drift"].append(n_drift)
        st["day_N"].append(self.N)
        st["lpa_time"].append(tl)
        self._ins_acc = 0.0
        self._ins_cnt = 0
        self.days_closed = max(self.days_closed, day + 1)

    # ------------------------------------------------------------------ communities, Eq. (13)
    def assoc_graph(self):
        """The association graph of the keyword points with n(t) >= c_min: neighbours (as positions in
        the node array, ascending) and weights a(t,u) of all pairs with n(t,u) >= c_min and
        a(t,u) >= theta_a, without the limit n_A."""
        c = self.cfg
        V = self.V
        kf = self.cooc.kf[:V].astype(np.float64)
        nodes = np.flatnonzero(kf >= c["c_min"])
        N = float(self.N)
        pt = kf / N if N else kf
        nb, wt = [], []
        for t in nodes.tolist():
            col, cnt = self.cooc.row(t)
            m = cnt >= c["c_min"]
            col = col[m]
            p = cnt[m].astype(np.float64) / N
            with np.errstate(divide="ignore", invalid="ignore"):
                npmi = np.log(p / (pt[t] * pt[col])) / np.maximum(-np.log(p), 1e-9)
            ok = npmi >= c["theta_a"]
            nb.append(np.searchsorted(nodes, col[ok]))
            wt.append(npmi[ok])
        return nodes, nb, wt

    def lpa(self):
        """Weighted asynchronous label propagation over the association graph, warm-started from the
        labels of the previous run; communities with fewer than lpa_min keyword points are not used."""
        c = self.cfg
        nodes, nb, wt = self.assoc_graph()
        n = len(nodes)
        if n == 0:
            return
        lab = self.lab_raw[nodes].copy()
        fresh = lab < 0
        lab[fresh] = nodes[fresh]
        V = self.V
        for _ in range(c["lpa_passes"]):
            changed = 0
            for i in self.rng.permutation(n).tolist():
                if len(nb[i]) == 0:
                    continue
                sc = np.bincount(lab[nb[i]], weights=wt[i], minlength=V)
                mx = sc.max()
                if sc[lab[i]] >= mx - 1e-12:
                    continue
                best = np.flatnonzero(sc >= mx - 1e-12)
                lab[i] = best[self.rng.integers(len(best))]
                changed += 1
            if changed == 0:
                break
        old = self.label[:V].copy() if self.track else None
        self.lab_raw[:] = -1
        self.lab_raw[nodes] = lab
        u, cnt = np.unique(lab, return_counts=True)
        big = u[cnt >= c["lpa_min"]]
        keep = np.isin(lab, big)
        self.label[:] = -1
        self.label[nodes[keep]] = lab[keep]
        if self.track:
            self.ch.terms.update(np.flatnonzero(old != self.label[:V]).tolist())

    # ------------------------------------------------------------------ search, Eq. (15)
    def graph_search(self, q_terms, mu=None, lam=None, topn=1000, prop=True):
        """Graph search: IDF-weighted query, expanded over the associations, matched against the keyword
        postings; the best items pass part of their score to the items they link to (max aggregation)."""
        c = self.cfg
        mu = c["mu_Q"] if mu is None else mu
        lam = c["lam"] if lam is None else lam
        q = np.unique(np.asarray(q_terms, dtype=np.int64))
        q = q[(q >= 0) & (q < self.V)]
        if len(q) == 0:
            return np.zeros(0, np.int64), np.zeros(0)
        idf = self.idf(q)
        qw = idf / np.sqrt((idf * idf).sum())
        v = np.zeros(self.V)
        v[q] = qw
        if mu > 0:
            for (idx, a), x in zip(self.assoc_get(q.tolist(), self.qcache), qw.tolist()):
                v[idx] += mu * x * a
        sup = np.flatnonzero(v)
        ids_l, w_l = [], []
        for t in sup.tolist():
            ids, w = self.pk.get(t)
            if len(ids):
                ids_l.append(ids)
                w_l.append(w * v[t])
        if not ids_l:
            return np.zeros(0, np.int64), np.zeros(0)
        ids = np.concatenate(ids_l)
        w = np.concatenate(w_l)
        s = np.bincount(ids, weights=w, minlength=self.n_items)
        if prop and lam > 0:
            nz = np.flatnonzero(s)
            top = nz[np.argsort(-s[nz], kind="stable")[: c["prop_top"]]]
            add = np.zeros_like(s)
            for d in top.tolist():
                sd = s[d]
                for j, r in self.links[d].items():
                    x = lam * r * sd
                    if x > add[j]:
                        add[j] = x
            s = s + add
        nz = np.flatnonzero(s)
        o = nz[np.argsort(-s[nz], kind="stable")[:topn]]
        return o, s[o]

    def bm25_search(self, q_terms, topn=1000):
        return self.full.search(q_terms, topn)

    # ------------------------------------------------------------------ management (Section 5.7)
    def delete(self, d):
        """Remove item d: its statistics, postings and co-occurrence counts, and all links to and from it.
        If d is the original of near-duplicates, its earliest duplicate becomes the original."""
        if d >= self.n_items or not self.alive[d]:
            return False
        terms = self.r_terms[d]
        s = int(self.src[d])
        self.df[terms] -= 1
        self.dfs[s, terms] -= 1
        self.N -= 1
        self.Ns[s] -= 1
        kt = self.kw_terms(d).copy()
        for t in terms.tolist():                        # keyword postings, tombstones included
            self.pk.remove_item(t, d)
            self.pa.remove_item(t, d)
        if len(kt):
            self.cooc.add(kt, -1)
        self.full.remove(d, terms)
        for j in list(self.links[d]):
            self.links[j].pop(d, None)
        for j in range(self.n_items):                   # directed lists: links to d without a link back
            if d in self.links[j]:
                del self.links[j][d]
                if self.track:
                    self.ch.links.add(j)
        if self.track:
            self.ch.links.update(self.links[d].keys())
            self.ch.links.add(d)
            self.ch.terms.update(terms.tolist())
            self._track_pairs(kt)
            self.ch.deleted.append(d)
        self.links[d] = {}
        self.kwn[d] = 0
        self.alive[d] = False
        if d in self.pending:
            self.pending.remove(d)
        self.dup[d] = -1
        reposts = np.flatnonzero((self.dup[: self.n_items] == d) & self.alive[: self.n_items])
        if len(reposts):
            first = int(reposts[0])
            self.dup[first] = -1
            self.dup[reposts[1:]] = first
            if self.track:
                self.ch.items.update(reposts.tolist())
                self.ch.promoted.append((first, d))
        self.acache, self.qcache = {}, {}
        return True

    def exact_keywords(self, d):
        """Keyword set and weights that a recomputation with the current statistics gives."""
        terms, sc = self.score(d)
        return self.topk(terms, sc)[:2]

    def audit(self):
        """Agreement of the maintained keyword sets with a recomputation (Table 5 of the paper)."""
        jac, same = [], 0
        ids = np.flatnonzero(self.alive[: self.n_items])
        for d in ids.tolist():
            a = set(self.exact_keywords(d)[0].tolist())
            b = set(self.kw_terms(d).tolist())
            j = len(a & b) / max(1, len(a | b))
            jac.append(j)
            same += j == 1
        n = len(ids)
        return dict(items=n, same=same / n if n else 1.0, jaccard=float(np.mean(jac)) if n else 1.0)

    def communities(self):
        """Keyword communities: label -> keyword points, strongest (largest n(t)) first."""
        V = self.V
        lab = self.label[:V]
        kf = self.cooc.kf[:V]
        out = {}
        for t in np.flatnonzero(lab >= 0).tolist():
            out.setdefault(int(lab[t]), []).append(t)
        for g, ts in out.items():
            ts.sort(key=lambda t: (-kf[t], t))
        return out

    def template_terms(self, s, limit=20):
        """Terms that the source factor treats as template text of source s: b_s(t) < tmpl_b."""
        V = self.V
        if s >= self.S or self.Ns[s] < self.cfg["min_src"] or not self.cfg["boiler"]:
            return []
        terms = np.flatnonzero(self.dfs[s, :V] > 0)
        b = self.bfac(s, terms)
        m = b < self.cfg["tmpl_b"]
        cov = self.dfs[s, terms[m]] / self.Ns[s]
        o = np.argsort(-cov, kind="stable")[:limit]
        return [(int(t), float(cv), float(bb)) for t, cv, bb in zip(terms[m][o], cov[o], b[m][o])]

    def summary(self):
        kf = self.cooc.kf[: self.V]
        return dict(items=int(self.N), item_ids=int(self.n_items), terms=int((self.df[: self.V] > 0).sum()),
                    keyword_points=int((kf > 0).sum()), sources=int(self.S),
                    links=int(sum(len(l) for l in self.links)), communities=len(self.communities()),
                    duplicates=int(((self.dup[: self.n_items] >= 0) & self.alive[: self.n_items]).sum()),
                    days_closed=int(self.days_closed))
