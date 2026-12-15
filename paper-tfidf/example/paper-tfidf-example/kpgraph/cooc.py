"""Sparse co-occurrence counts of keyword points.

n(t) is the number of items with t among their keyword points and n(t,u) the number with both t and u
(Section 4.4). The counts are kept as one dictionary per keyword point, so that the memory grows with
the pairs that occur rather than with the square of the vocabulary.
"""
import numpy as np

from .arrays import grow

_E_I = np.zeros(0, np.int64)


class Cooc:
    def __init__(self):
        self.rows = []                       # rows[t] = {u: n(t,u)} for u != t
        self.kf = np.zeros(0, np.int64)      # n(t)

    def ensure(self, V):
        if len(self.rows) < V:
            self.rows.extend({} for _ in range(V - len(self.rows)))
            self.kf = grow(self.kf, V)

    def add(self, kt, delta=1):
        """Count (delta = 1) or uncount (delta = -1) the keyword set kt of one item."""
        kt = [int(t) for t in kt]
        rows = self.rows
        for t in kt:
            self.kf[t] += delta
            row = rows[t]
            for u in kt:
                if u != t:
                    v = row.get(u, 0) + delta
                    if v:
                        row[u] = v
                    else:
                        del row[u]

    def row(self, t):
        """Columns (ascending) and counts n(t,u) of the keyword points that co-occur with t."""
        r = self.rows[t]
        if not r:
            return _E_I, _E_I
        cols = np.fromiter(r.keys(), np.int64, len(r))
        cnts = np.fromiter(r.values(), np.int64, len(r))
        o = np.argsort(cols)
        return cols[o], cnts[o]

    def __getstate__(self):
        return dict(rows=self.rows, kf=self.kf[: len(self.rows)].copy())

    def __setstate__(self, st):
        self.rows, self.kf = st["rows"], st["kf"]

    def n_pairs(self):
        return sum(len(r) for r in self.rows) // 2
