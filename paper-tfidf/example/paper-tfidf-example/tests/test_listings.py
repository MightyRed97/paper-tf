"""The paper's three listings (kpgraph/listings.py) against the engine on a small generated stream."""
import unittest

import numpy as np

from experiments.replay import new_engine
from kpgraph.listings import (KeywordExtractor, KeywordPointGraph, drifted_terms, is_duplicate,
                              items_to_recheck)
from synth import generate


class ListingsAgainstEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        C = generate(7, 0.05)
        cls.C, cls.tok = C, C.vb.tok
        # the listings scan the same window for every keyword point and do not refresh
        eng = new_engine(C, dict(refresh=False, hub=1.0), 7, keep_initial=False)
        ke, kg = KeywordExtractor(), KeywordPointGraph()
        cls.mismatch, cls.ties, cls.max_wdiff = 0, 0, 0.0
        for d in range(C.N):
            it = C.items[d]
            eng.insert(int(C.src[d]), it["title"], it["tags"], it["body"], day=int(C.day[d]))
            fields = {f: [cls.tok[t] for t in it[f]] for f in ("title", "tags", "body")}
            x = ke.add(fields, int(C.src[d]))
            kw = ke.keywords(x, int(C.src[d]))
            mine = dict(zip([cls.tok[t] for t in eng.kw_terms(d)], eng.kw_weights(d).tolist()))
            if set(mine) != set(kw):
                cls.mismatch += 1
                s = sorted(ke.scores(x, int(C.src[d])).values(), reverse=True)
                cls.ties += len(s) > 10 and abs(s[9] - s[10]) < 1e-9
            else:
                cls.max_wdiff = max(cls.max_wdiff, max(abs(mine[t] - kw[t]) for t in kw))
            kg.insert(d, dict(zip(eng.kw_terms(d).tolist(), eng.kw_weights(d).tolist())))
        cls.eng, cls.kg = eng, kg

    def test_listing1_keyword_points(self):
        """Listing 1 gives the engine's keyword points, except where the K-th and (K+1)-th scores tie
        exactly (the listing breaks ties by the term, the engine by the term number)."""
        self.assertEqual(self.mismatch, self.ties)
        self.assertLess(self.mismatch, 0.03 * self.C.N)
        self.assertLess(self.max_wdiff, 1e-12)

    def test_listing2_links(self):
        """Listing 2, given the engine's keyword points, stores exactly the engine's links."""
        same = sum(set(self.eng.links[d]) == set(self.kg.links[d]) for d in range(self.C.N))
        self.assertEqual(same, self.C.N)
        d = self.C.N - 1
        for j, r in self.eng.links[d].items():
            self.assertAlmostEqual(r, self.kg.links[d][j], places=6)

    def test_listing2_duplicate_gate(self):
        self.assertTrue(is_duplicate(0.9, {"a", "b", "c"}, {"a", "b", "c", "d"}))
        self.assertFalse(is_duplicate(0.7, {"a"}, {"a"}))           # relation below theta_dup
        self.assertFalse(is_duplicate(0.95, {"a", "b"}, {"c", "d"}))  # bodies differ


class Listing3AgainstEngine(unittest.TestCase):
    def test_drifted_terms(self):
        ref = {"a": 2.0, "b": 3.0}
        self.assertEqual(drifted_terms({"a": 2.04, "b": 3.2, "c": 5.0}, ref), ["b"])
        self.assertEqual(ref, {"a": 2.0, "b": 3.2, "c": 5.0})

    def test_boundary_test_matches_engine(self):
        """Eq. (11) as written in Listing 3 selects the same items as the engine's boundary test."""
        C = generate(11, 0.05)
        eng = new_engine(C, None, 11, keep_initial=False)
        n = int(np.searchsorted(C.day, 40))
        for d in range(n):
            it = C.items[d]
            while eng.days_closed < C.day[d]:
                eng.end_of_day(eng.days_closed)
            eng.insert(int(C.src[d]), it["title"], it["tags"], it["body"], day=int(C.day[d]))
        eng.end_of_day(eng.days_closed)                          # all items in the postings of all terms
        V = eng.V
        idf_now = np.log((eng.N + 1.0) / (eng.df[:V] + 1.0)) + 1.0
        keyword_sets = {d: set(eng.kw_terms(d).tolist()) for d in range(eng.n_items)}
        checked = 0
        for t in np.flatnonzero(eng.df[:V] > 3)[:60].tolist():
            for idf_t in (idf_now[t] * 0.8, idf_now[t] * 1.2):  # a fall and a rise of the IDF
                ids, tfv = eng.pa.get(t)
                tf = {int(d): {t: float(v)} for d, v in zip(ids, tfv)}
                got = items_to_recheck(t, idf_t, {t: ids.tolist()}, keyword_sets, eng.sK, eng.sK1, tf,
                                       lambda d, u: float(eng.bfac_items(np.array([d]), u)[0]))
                self.assertEqual(sorted(got), sorted(eng.affected(t, idf_t).tolist()))
                checked += len(got)
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
