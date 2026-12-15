"""Growable numpy storage: per-item rows of varying length and per-term postings lists."""
import numpy as np


def grow(a, n, fill=0):
    """Return `a` with room for at least `n` entries along axis 0 (capacity doubles)."""
    cap = len(a)
    if n <= cap:
        return a
    b = np.full((max(n, 2 * cap, 16),) + a.shape[1:], fill, dtype=a.dtype)
    b[:cap] = a
    return b


def grow2(a, n0, n1, fill=0):
    """Return the 2-D array `a` with room for at least n0 x n1 entries."""
    c0, c1 = a.shape
    if n0 <= c0 and n1 <= c1:
        return a
    s0 = c0 if n0 <= c0 else max(n0, 2 * c0, 16)
    s1 = c1 if n1 <= c1 else max(n1, 2 * c1, 16)
    b = np.full((s0, s1), fill, dtype=a.dtype)
    b[:c0, :c1] = a
    return b


class Ragged:
    """Rows of varying length kept in one flat array: row i is flat[off[i]:off[i + 1]]."""

    def __init__(self, dtype):
        self.flat = np.zeros(1024, dtype)
        self.off = np.zeros(1024, np.int64)
        self.n = 0

    def append(self, row):
        a = int(self.off[self.n])
        b = a + len(row)
        self.flat = grow(self.flat, b)
        self.flat[a:b] = row
        self.off = grow(self.off, self.n + 2)
        self.off[self.n + 1] = b
        self.n += 1

    def __getitem__(self, i):
        return self.flat[self.off[i]:self.off[i + 1]]

    def __len__(self):
        return self.n

    def lengths(self):
        return np.diff(self.off[: self.n + 1])

    def flat_view(self):
        """All rows: the flat values and the n + 1 offsets."""
        return self.flat[: self.off[self.n]], self.off[: self.n + 1]

    def __getstate__(self):                      # snapshots keep the rows, not the spare capacity
        return dict(flat=self.flat[: self.off[self.n]].copy(), off=self.off[: self.n + 1].copy(), n=self.n)

    def __setstate__(self, st):
        self.flat, self.off, self.n = st["flat"], st["off"], st["n"]


class Postings:
    """Postings lists of all terms: item ids (int32) and values (float32) in arrival order, so that
    the most recent items of a term are at the tail of its list."""

    def __init__(self):
        self.ids = []
        self.w = []
        self.n = np.zeros(0, np.int64)

    def ensure(self, V):
        if len(self.ids) < V:
            k = V - len(self.ids)
            self.ids.extend([None] * k)
            self.w.extend([None] * k)
            self.n = grow(self.n, V)

    def _grow(self, t, need):
        ids = self.ids[t]
        if ids is None:
            cap = max(8, need)
            self.ids[t] = np.empty(cap, np.int32)
            self.w[t] = np.empty(cap, np.float32)
            return
        cap = len(ids)
        if need <= cap:
            return
        new = max(need, 2 * cap)
        a = np.empty(new, np.int32)
        a[:cap] = ids
        self.ids[t] = a
        b = np.empty(new, np.float32)
        b[:cap] = self.w[t]
        self.w[t] = b

    def append(self, t, i, w):
        n = self.n[t]
        self._grow(t, n + 1)
        self.ids[t][n] = i
        self.w[t][n] = w
        self.n[t] = n + 1

    def extend(self, t, ids, w):
        n = self.n[t]
        self._grow(t, n + len(ids))
        self.ids[t][n:n + len(ids)] = ids
        self.w[t][n:n + len(ids)] = w
        self.n[t] = n + len(ids)

    def get(self, t, last=None):
        """The postings of t, or only its `last` most recent ones."""
        n = self.n[t]
        if n == 0:
            return _EMPTY_I, _EMPTY_W
        s = 0 if last is None else max(0, n - last)
        return self.ids[t][s:n], self.w[t][s:n]

    def __getstate__(self):
        k = len(self.ids)
        return dict(ids=[None if a is None else a[: self.n[t]].copy() for t, a in enumerate(self.ids)],
                    w=[None if a is None else a[: self.n[t]].copy() for t, a in enumerate(self.w)],
                    n=self.n[:k].copy())

    def __setstate__(self, st):
        self.ids, self.w, self.n = st["ids"], st["w"], st["n"]

    def remove_item(self, t, d):
        """Remove every posting of item d from the list of t."""
        n = int(self.n[t])
        if n == 0:
            return
        ids = self.ids[t][:n]
        keep = ids != d
        k = int(keep.sum())
        if k == n:
            return
        self.ids[t][:k] = ids[keep]
        self.w[t][:k] = self.w[t][:n][keep]
        self.n[t] = k


_EMPTY_I = np.zeros(0, np.int32)
_EMPTY_W = np.zeros(0, np.float32)
