"""The three listings of the paper, verbatim.

Listing 1: field-weighted, source-aware TF-IDF keyword points (Section 4.3).
Listing 2: insertion of an item: keyword postings, co-occurrence counts and links (Section 5.2).
Listing 3: drift detection and the boundary test of the lazy refresh (Section 5.3).

They are short, readable versions of what kpgraph.engine does with numpy arrays; tests/test_listings.py
checks that they give the same keyword points, links and refresh decisions as the engine.
"""

# ---------------------------------------------------------------- Listing 1
import math
from collections import Counter, defaultdict

FIELD_WEIGHT = {"title": 3.0, "tags": 3.0, "body": 1.0}     # alpha_f of Eq. (1)


class KeywordExtractor:
    """Field-weighted, source-aware TF-IDF keyword points, Eqs. (1)-(6)."""

    def __init__(self, k=10, theta_b=0.3, min_src=50):
        self.k, self.theta_b, self.min_src = k, theta_b, min_src
        self.n = 0                              # N, items seen
        self.df = Counter()                     # df(t)
        self.n_src = Counter()                  # N_s
        self.df_src = defaultdict(Counter)      # df_s(t)

    @staticmethod
    def counts(fields):
        """Eq. (1): weighted counts x(t,d) of the segmented fields of an item."""
        x = Counter()
        for field, words in fields.items():
            for w in words:
                x[w] += FIELD_WEIGHT[field]
        return x

    def add(self, fields, src):
        """Update the corpus statistics with a new item; returns x(t,d)."""
        x = self.counts(fields)
        self.n += 1
        self.n_src[src] += 1
        for t in x:
            self.df[t] += 1
            self.df_src[src][t] += 1
        return x

    def source_factor(self, t, src):
        """Eq. (4): a template term is frequent in one source and rare elsewhere."""
        ns = self.n_src[src]
        if ns < self.min_src:
            return 1.0
        dfs = self.df_src[src][t]
        cov, rho = dfs / ns, dfs / max(self.df[t], 1)
        return 1.0 - rho ** 2 * min(1.0, cov / self.theta_b)

    def scores(self, x, src):
        """Eqs. (2), (3) and (5)."""
        s = {}
        for t, xt in x.items():
            tf = 1.0 + math.log(xt)
            idf = math.log((self.n + 1) / (self.df[t] + 1)) + 1.0
            s[t] = tf * idf * self.source_factor(t, src)
        return s

    def keywords(self, x, src):
        """Eq. (6): the K keyword points of an item with unit-length weights."""
        ranked = sorted(self.scores(x, src).items(), key=lambda kv: (-kv[1], kv[0]))
        top = [(t, v) for t, v in ranked[: self.k] if v > 0]
        norm = math.sqrt(sum(v * v for _, v in top)) or 1.0
        return {t: v / norm for t, v in top}


# ---------------------------------------------------------------- Listing 2
class KeywordPointGraph:
    """Keyword postings, co-occurrence counts for Eq. (7) and data links, Eq. (9)."""

    def __init__(self, P=400, L=10, L_max=20, theta_r=0.2):
        self.P, self.L, self.L_max, self.theta_r = P, L, L_max, theta_r
        self.post = defaultdict(list)           # t -> [(item, w(t, item))]
        self.kf = Counter()                     # n(t)
        self.co = Counter()                     # n(t,u), keys with t < u
        self.links = {}                         # item -> {item: r}
        self.n = 0

    def insert(self, d, kw):
        """Add item d with keyword points kw = {t: w(t,d)}; return its relations."""
        r = Counter()
        for t, w in kw.items():                 # Eq. (8), mu_L = 0, over Eq. (9)
            for j, wj in self.post[t][-self.P:]:
                r[j] += w * wj
        self.n += 1
        for t, w in kw.items():
            self.post[t].append((d, w))
            self.kf[t] += 1
        ts = sorted(kw)
        for i, t in enumerate(ts):
            for u in ts[i + 1:]:
                self.co[t, u] += 1
        self.links[d] = {}
        best = sorted(((v, j) for j, v in r.items() if v >= self.theta_r), reverse=True)
        for v, j in best[: self.L]:
            self.links[d][j] = v
            lj = self.links[j]                  # the older item keeps <= L_max links
            if len(lj) < self.L_max:
                lj[d] = v
            else:
                weakest = min(lj, key=lj.get)
                if lj[weakest] < v:
                    del lj[weakest]
                    lj[d] = v
        return r


def is_duplicate(r0, body_d, body_j, theta_dup=0.8, theta_j=0.7):
    """Eq. (12): direct relation of the best candidate, then template-free words."""
    inter = len(body_d & body_j)
    return r0 >= theta_dup and inter / max(1, len(body_d | body_j)) >= theta_j


# ---------------------------------------------------------------- Listing 3
def drifted_terms(idf_now, idf_ref, eps=0.05):
    """Eq. (10): terms whose IDF moved by more than eps since their last trigger."""
    out = [t for t, v in idf_now.items() if abs(v - idf_ref.setdefault(t, v)) > eps]
    for t in out:
        idf_ref[t] = idf_now[t]
    return out


def items_to_recheck(t, idf_t, items_with, keyword_sets, s_k, s_k1, tf, factor):
    """Eq. (11): items whose keyword set can change when t takes the IDF idf_t."""
    out = []
    for d in items_with[t]:
        s_new = tf[d][t] * idf_t * factor(d, t)
        if t in keyword_sets[d]:
            if s_new < s_k1[d]:                 # a keyword point may leave the set
                out.append(d)
        elif s_new > s_k[d]:                    # another term may enter it
            out.append(d)
    return out
