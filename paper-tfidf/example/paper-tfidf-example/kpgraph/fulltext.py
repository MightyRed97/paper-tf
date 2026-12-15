"""Full-text index of all terms with their raw counts, BM25 ranking over it, and reciprocal rank fusion
of two rankings (Eq. 16 of the paper)."""
import numpy as np

from .arrays import grow


class FullText:
    """Postings of every term: (item, number of occurrences in the item), plus item lengths."""

    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.ids = []                        # per term: item ids (int32)
        self.tf = []                         # per term: raw counts (int32)
        self.n = np.zeros(0, np.int64)       # per term: postings in use = df(t)
        self.dl = np.zeros(0)                # per item: number of words
        self.alive = np.zeros(0, bool)
        self.n_items = 0                     # item slots
        self.n_docs = 0                      # items in the index
        self._norm = None

    def ensure(self, V):
        if len(self.ids) < V:
            k = V - len(self.ids)
            self.ids.extend([None] * k)
            self.tf.extend([None] * k)
            self.n = grow(self.n, V)

    def add(self, d, terms, raw):
        """Index item d with its distinct terms (ascending) and their raw counts."""
        for t, c in zip(terms.tolist(), raw.tolist()):
            n = self.n[t]
            a = self.ids[t]
            if a is None:
                self.ids[t] = a = np.empty(8, np.int32)
                self.tf[t] = np.empty(8, np.int32)
            elif n == len(a):
                b = np.empty(2 * n, np.int32)
                b[:n] = a
                self.ids[t] = a = b
                b = np.empty(2 * n, np.int32)
                b[:n] = self.tf[t]
                self.tf[t] = b
            a[n] = d
            self.tf[t][n] = c
            self.n[t] = n + 1
        self.dl = grow(self.dl, d + 1)
        self.alive = grow(self.alive, d + 1)
        self.dl[d] = raw.astype(np.float64).sum()
        self.alive[d] = True
        self.n_items = max(self.n_items, d + 1)
        self.n_docs += 1
        self._norm = None

    def remove(self, d, terms):
        """Remove item d, whose distinct terms are `terms`, from the index."""
        if d >= self.n_items or not self.alive[d]:
            return
        for t in terms.tolist():
            n = int(self.n[t])
            ids = self.ids[t][:n]
            keep = ids != d
            k = int(keep.sum())
            self.ids[t][:k] = ids[keep]
            self.tf[t][:k] = self.tf[t][:n][keep]
            self.n[t] = k
        self.alive[d] = False
        self.n_docs -= 1
        self._norm = None

    def __getstate__(self):
        st = self.__dict__.copy()
        st["ids"] = [None if a is None else a[: self.n[t]].copy() for t, a in enumerate(self.ids)]
        st["tf"] = [None if a is None else a[: self.n[t]].copy() for t, a in enumerate(self.tf)]
        st["n"] = self.n[: len(self.ids)].copy()
        st["dl"], st["alive"] = self.dl[: self.n_items].copy(), self.alive[: self.n_items].copy()
        st["_norm"] = None
        return st

    def postings(self, t):
        n = int(self.n[t]) if t < len(self.n) else 0
        if n == 0:
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        return self.ids[t][:n], self.tf[t][:n]

    def norm(self):
        """Length normalization k1 (1 - b + b dl / avgdl) of every item."""
        if self._norm is None:
            dl = self.dl[: self.n_items]
            mean = dl[self.alive[: self.n_items]].mean() if self.n_docs else 1.0
            self._norm = self.k1 * (1 - self.b + self.b * dl / mean)
        return self._norm

    def search(self, q_terms, topn=1000):
        """BM25 ranking of the items for a query given as term ids; returns (items, scores)."""
        q = np.unique(np.asarray(q_terms, dtype=np.int64))
        q = q[(q >= 0) & (q < len(self.n))]
        s = np.zeros(self.n_items)
        if len(q) and self.n_docs:
            norm = self.norm()
            df = self.n[q]
            idf = np.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            for t, it in zip(q.tolist(), idf):
                ii, c = self.postings(t)
                if len(ii) == 0:
                    continue
                tf = c.astype(np.float64)
                s[ii] += it * tf * (self.k1 + 1) / (tf + norm[ii])
        nz = np.flatnonzero(s)
        o = nz[np.argsort(-s[nz], kind="stable")[:topn]]
        return o, s[o]


def rrf(lists, k=60, topn=1000, scores=False):
    """Reciprocal rank fusion, Eq. (16): sum over the rankings of 1 / (k + rank)."""
    sc = {}
    for o in lists:
        for r, d in enumerate(np.asarray(o).tolist()):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r + 1)
    items = sorted(sc.items(), key=lambda x: -x[1])[:topn]
    ids = np.array([d for d, _ in items], dtype=np.int64)
    if scores:
        return ids, np.array([v for _, v in items])
    return ids
