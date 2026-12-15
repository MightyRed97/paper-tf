"""Term dictionary: segmented words to integer ids, in order of first appearance."""
import numpy as np


class TermDict:
    def __init__(self, words=()):
        self.index = {}
        self.text = []
        for w in words:
            self.add(w)

    def __len__(self):
        return len(self.text)

    def __contains__(self, w):
        return w in self.index

    def add(self, w):
        i = self.index.get(w)
        if i is None:
            i = len(self.text)
            self.index[w] = i
            self.text.append(w)
        return i

    def get(self, w):
        return self.index.get(w)

    def ids(self, words, add=True):
        """Ids of a sequence of words; unknown words are added, or skipped when add is False."""
        if add:
            return np.array([self.add(w) for w in words], dtype=np.int32)
        return np.array([i for i in (self.index.get(w) for w in words) if i is not None], dtype=np.int32)
