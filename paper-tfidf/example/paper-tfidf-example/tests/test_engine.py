"""Equations and invariants of the engine (kpgraph/engine.py)."""
import math
import pickle
import unittest

import numpy as np

from experiments.replay import new_engine, replay
from kpgraph import KPGraph, rrf
from synth import generate


def small_engine(cfg=None):
    """An engine with two sources and a few hand-made items."""
    eng = KPGraph(cfg, seed=1)
    a = eng.add_source("a", "Source A", "NEWS")
    b = eng.add_source("b", "Source B", "GOV")
    return eng, a, b


class Equations(unittest.TestCase):
    def test_tfidf_and_weights(self):
        """Eqs. (1)-(3), (5), (6): field-weighted sublinear tf times smoothed idf; unit-length weights."""
        eng, a, b = small_engine()
        eng.insert_words(a, ["battery"], [], ["battery", "line", "line"])
        d = eng.insert_words(b, ["drone"], [], ["route", "line"])
        terms, s = eng.score(d)
        words = [eng.vocab.text[t] for t in terms]
        N = 2
        for w, v in zip(words, s):
            x = {"drone": 3.0, "route": 1.0, "line": 1.0}[w]
            df = {"drone": 1, "route": 1, "line": 2}[w]
            self.assertAlmostEqual(v, (1 + math.log(x)) * (math.log((N + 1) / (df + 1)) + 1), places=12)
        self.assertAlmostEqual(float((eng.kw_weights(d) ** 2).sum()), 1.0, places=12)
        self.assertEqual(eng.vocab.text[eng.kw_terms(d)[0]], "drone")     # title words count three times

    def test_source_factor(self):
        """Eq. (4): a term in every item of one source and in no other gets b = 0 and is never a keyword
        point; a term spread over sources keeps most of its weight; no factor below min_src items."""
        eng, a, b = small_engine(dict(min_src=5))
        for i in range(10):
            eng.insert_words(a, [f"topic{i % 3}"], [], ["Source A portal", f"word{i}", "shared"])
            eng.insert_words(b, [f"topic{i % 3}"], [], [f"other{i}", "shared"])
        tid = eng.vocab.get("Source A portal")
        self.assertEqual(float(eng.bfac(a, np.array([tid]))[0]), 0.0)
        sh = eng.vocab.get("shared")
        self.assertAlmostEqual(float(eng.bfac(a, np.array([sh]))[0]), 0.75)   # rho = 1/2, coverage = 1
        last = eng.n_items - 2                                     # the last item of source a
        self.assertNotIn(tid, eng.kw_terms(last).tolist())
        eng2, a2, _ = small_engine(dict(min_src=50))
        eng2.insert_words(a2, ["x"], [], ["Source A portal"])
        self.assertEqual(float(eng2.bfac(a2, np.array([eng2.vocab.get("Source A portal")]))[0]), 1.0)

    def test_fewer_than_k_keyword_points(self):
        eng, a, _ = small_engine()
        d = eng.insert_words(a, ["one"], [], ["two"])
        self.assertEqual(len(eng.kw_terms(d)), 2)
        self.assertEqual(eng.sK[d], 0.0)                           # fewer than K: no K-th score

    def test_association_npmi(self):
        """Eq. (7): NPMI of two keyword points from their counts."""
        eng, a, _ = small_engine(dict(c_min=2, theta_a=-1.0, K=2))
        for i in range(4):
            eng.insert_words(a, ["alpha", "beta"], [], [])
        for i in range(4):
            eng.insert_words(a, ["alpha", f"gamma{i}"], [], [])
        for i in range(2):
            eng.insert_words(a, ["beta", f"delta{i}"], [], [])
        al, be = eng.vocab.get("alpha"), eng.vocab.get("beta")
        idx, val = eng.assoc_row(al)
        N, nt, nu, ntu = 10, 8, 6, 4
        expect = math.log(ntu * N / (nt * nu)) / -math.log(ntu / N)
        self.assertAlmostEqual(float(val[list(idx).index(be)]), expect, places=12)

    def test_rrf(self):
        """Eq. (16): an item ranked first by both rankings wins; scores are sums of 1 / (k + rank)."""
        ids, sc = rrf([np.array([5, 7, 9]), np.array([5, 9])], k=60, scores=True)
        self.assertEqual(ids.tolist(), [5, 9, 7])
        self.assertAlmostEqual(sc[0], 2 / 61)


class StreamInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C = generate(7, 0.05)
        cls.eng, cls.xs = replay(cls.C, None, 7, ckpt_every=60)

    def test_links(self):
        eng = self.eng
        L, L_max, theta = eng.cfg["L"], eng.cfg["L_max"], eng.cfg["theta_r"]
        n = eng.n_items
        self.assertTrue(all(len(lk) <= L_max for lk in eng.links))
        self.assertTrue(all(r >= theta for lk in eng.links for r in lk.values()))
        self.assertGreater(sum(len(lk) for lk in eng.links) / n, 5)

    def test_duplicates_are_reposts(self):
        """Every item flagged by Eq. (12) is a repost of the same original (precision 1 in Table 7)."""
        C, eng = self.C, self.eng
        dup = eng.dup[: C.N]
        flagged = np.flatnonzero(dup >= 0)
        self.assertGreater(len(flagged), 0.8 * (C.dup_of >= 0).sum())
        self.assertTrue((C.root[dup[flagged]] == C.root[flagged]).all())

    def test_refresh_keeps_keyword_sets_current(self):
        """The lazy refresh keeps more keyword sets equal to a recomputation than keeping them from
        insertion (Table 5), and audit() agrees with the experiments' checkpoint."""
        last = self.xs["ckpt"][-1]
        self.assertGreater(last["same_lazy"], last["same_frozen"])
        self.assertGreater(last["same_lazy"], 0.95)
        self.assertAlmostEqual(self.eng.audit()["same"], last["same_lazy"])

    def test_communities_and_placement(self):
        eng = self.eng
        comms = eng.communities()
        self.assertGreaterEqual(len(comms), 10)
        self.assertTrue(all(len(ts) >= eng.cfg["lpa_min"] for ts in comms.values()))
        placed = eng.part[: eng.n_items] >= 0
        self.assertGreater(placed.mean(), 0.95)

    def test_search(self):
        """Graph search and BM25 both rank items that contain a subtopic term first."""
        C, eng = self.C, self.eng
        t = C.vb.sub_ids[8][0][0]                                  # "drone delivery"
        for ids in (eng.graph_search([t], topn=20)[0], eng.full.search([t], 20)[0]):
            self.assertEqual(len(ids), 20)
            self.assertTrue(all(C.sub[d] // 4 == 8 or C.sec[d] == 8 for d in ids[:10]))


class Management(unittest.TestCase):
    def test_delete_restores_counts(self):
        """After deleting items, statistics, co-occurrence counts, postings and links are those of the
        remaining items, and a repost of a deleted original becomes the original."""
        C = generate(3, 0.02)
        eng, _ = replay(C, None, 3, ckpt=False)
        n = eng.n_items
        orig = int(np.flatnonzero(eng.dup[:n] >= 0)[0])
        orig = int(eng.dup[orig])
        victims = [orig, 5, n // 2]
        for d in victims:
            self.assertTrue(eng.delete(d))
        alive = np.flatnonzero(eng.alive[:n])
        V = eng.V
        df = np.zeros(V, np.int64)
        kf = np.zeros(V, np.int64)
        pairs = {}
        for d in alive:
            df[eng.terms_of(d)] += 1
            kt = sorted(eng.kw_terms(d).tolist())
            kf[kt] += 1
            for i, t in enumerate(kt):
                for u in kt[i + 1:]:
                    pairs[t, u] = pairs.get((t, u), 0) + 1
        self.assertTrue((eng.df[:V] == df).all())
        self.assertTrue((eng.cooc.kf[:V] == kf).all())
        self.assertEqual({(t, u): c for t in range(V) for u, c in eng.cooc.rows[t].items() if t < u}, pairs)
        for d in victims:
            self.assertTrue(all(d not in lk for lk in eng.links))
            for t in eng.terms_of(d).tolist():
                self.assertNotIn(d, eng.full.postings(t)[0].tolist())
                self.assertNotIn(d, eng.pk.get(t)[0].tolist())
        reposts = np.flatnonzero(C.root == orig)
        survivors = [int(r) for r in reposts if r != orig and eng.alive[r]]
        if survivors:
            self.assertEqual(eng.dup[survivors[0]], -1)

    def test_promotion_skips_deleted_reposts(self):
        """Original O with reposts R1 < R2 < ...: deleting R1 and then O makes R2 the original, and the
        count of near-duplicates covers live items only."""
        C = generate(3, 0.02)
        eng, _ = replay(C, None, 3, ckpt=False)
        n = eng.n_items
        dup = eng.dup[:n]
        roots, counts = np.unique(dup[dup >= 0], return_counts=True)
        o = int(roots[np.argmax(counts >= 3)])
        reps = np.flatnonzero(dup == o).tolist()
        before = eng.summary()["duplicates"]
        eng.delete(reps[0])
        self.assertEqual(eng.summary()["duplicates"], before - 1)
        eng.delete(o)
        self.assertEqual(eng.dup[reps[1]], -1)
        self.assertTrue(all(eng.dup[r] == reps[1] for r in reps[2:]))
        self.assertTrue(all(eng.alive[eng.dup[d]] for d in np.flatnonzero(eng.dup[:n] >= 0)))

    def test_queries_and_snapshots_do_not_change_links(self):
        """With associations in the links (mu_L = 0.5), searching during the day and restarting from a
        snapshot taken in the middle of a day leave the links as they are without either."""
        C = generate(5, 0.03)
        cfg = dict(mu_L=0.5)
        a = new_engine(C, cfg, 5)
        b = new_engine(C, cfg, 5)

        def feed(e, lo, hi, query=False):
            for j in range(lo, hi):
                it = C.items[j]
                while e.days_closed < C.day[j]:
                    e.end_of_day(e.days_closed)
                e.insert(int(C.src[j]), it["title"], it["tags"], it["body"], day=int(C.day[j]))
                if query and j % 50 == 0:
                    e.graph_search(e.kw_terms(j)[:2])
        cut = int(np.searchsorted(C.day, C.day[C.N // 2])) + 3          # three items into a day
        feed(a, 0, C.N)
        feed(b, 0, cut, query=True)
        b = pickle.loads(pickle.dumps(b))
        feed(b, cut, C.N, query=True)
        self.assertEqual(a.links, b.links)
        self.assertTrue(all(np.array_equal(a.kw_terms(d), b.kw_terms(d)) for d in range(C.N)))

    def test_snapshot_continues_identically(self):
        """A pickled engine, loaded and fed the rest of the stream, ends in the same state."""
        C = generate(5, 0.03)
        a = new_engine(C, None, 5)
        b = new_engine(C, None, 5)

        def feed(e, lo, hi):
            for j in range(lo, hi):
                it = C.items[j]
                while e.days_closed < C.day[j]:
                    e.end_of_day(e.days_closed)
                e.insert(int(C.src[j]), it["title"], it["tags"], it["body"], day=int(C.day[j]))
        half = C.N // 2
        feed(a, 0, C.N)
        feed(b, 0, half)
        b = pickle.loads(pickle.dumps(b))
        feed(b, half, C.N)
        n = C.N
        self.assertTrue(all(np.array_equal(a.kw_terms(d), b.kw_terms(d)) and
                            np.array_equal(a.kw_weights(d), b.kw_weights(d)) for d in range(n)))
        self.assertEqual(a.links, b.links)
        self.assertTrue(np.array_equal(a.label[: a.V], b.label[: b.V]))
        self.assertEqual(a.stats["day_recheck"], b.stats["day_recheck"])
        q = [int(C.vb.sub_ids[2][1][0])]
        self.assertTrue(np.array_equal(a.full.search(q)[1], b.full.search(q)[1]))


if __name__ == "__main__":
    unittest.main()
