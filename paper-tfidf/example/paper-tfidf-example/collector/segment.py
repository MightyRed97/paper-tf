"""Word segmentation of the processing layer (Section 4.1 of the paper).

Chinese text is segmented with jieba and a custom dictionary of the industry terms, place names and
company names of the analysts' taxonomy (config/userdict.txt). A part-of-speech filter keeps nouns,
verbal nouns, place and organization names, other proper nouns, abbreviations and English terms, and
drops person names, numbers and function words; stop words are removed, and so are single Chinese
characters that are not in the dictionary (such as 百 in 百兆瓦时), which jieba often tags as nouns.

Without jieba, a forward maximum matching over the custom dictionary keeps only the Chinese words of
the dictionary (and every Latin word), which is enough to try the system but not for real collections.

Queries are matched to the known terms: a phrase separated by commas is taken whole if it is a term,
Chinese text is segmented, and other text is matched greedily against the multi-word terms, so that
"Xiangan County drone delivery" finds the two terms of the replay vocabulary.
"""
import os
import re

KEEP_POS = {"n", "ng", "nz", "ns", "nt", "nw", "vn", "eng", "j"}
_CJK = re.compile("[%s-%s%s-%s]" % (chr(0x3400), chr(0x4DBF), chr(0x4E00), chr(0x9FFF)))   # CJK ideographs
_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9+&.\-]*")
_NOISE = re.compile(r"[\W\d_]+")                          # only digits, punctuation or symbols
_PHRASES = re.compile("[,;\n%s]+" % "".join(chr(c) for c in (0xFF0C, 0xFF1B, 0x3001)))   # , ; and full-width


def load_dictionary(path):
    """Words and part-of-speech tags of a jieba user dictionary ("word [freq] [tag]" per line)."""
    out = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                tag = parts[-1] if len(parts) > 1 and not parts[-1].isdigit() else "nz"
                out[parts[0]] = tag
    return out


def load_stopwords(path):
    if not path or not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip() and not ln.startswith("#")}


class Segmenter:
    def __init__(self, userdict=None, stopwords=None, use_jieba=True):
        self.userdict = userdict
        self.dict_words = load_dictionary(userdict)
        self.stop = load_stopwords(stopwords)
        self._pos = None
        if use_jieba:
            try:
                import warnings
                with warnings.catch_warnings():         # jieba's source has escapes that newer
                    warnings.simplefilter("ignore", SyntaxWarning)   # Pythons warn about
                    import jieba
                    import jieba.posseg
                jieba.setLogLevel(60)
                tk = jieba.Tokenizer()
                for w, tag in self.dict_words.items():    # the file has comments, which jieba's loader lacks
                    tk.add_word(w, tag=tag)
                self._pos = jieba.posseg.POSTokenizer(tk)
            except ImportError:
                self._pos = None
        self.backend = "jieba" if self._pos is not None else "dictionary"
        self._maxlen = max((len(w) for w in self.dict_words), default=1)
        self._qcache = (-1, None, None)

    def _keep(self, w):
        if not w or w in self.stop or w.lower() in self.stop or _NOISE.fullmatch(w):
            return False
        return not (len(w) == 1 and _CJK.match(w) and w not in self.dict_words)

    def words(self, text):
        """The segmented, filtered words of a text."""
        if not text:
            return []
        if self._pos is not None:
            out = []
            for w, flag in self._pos.cut(text):
                w = w.strip()
                if self._keep(w) and (w in self.dict_words or flag in KEEP_POS):
                    out.append(w)
            return out
        return self._dictionary_words(text)

    def _dictionary_words(self, text):
        out = []
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            if _CJK.match(ch):
                for L in range(min(self._maxlen, n - i), 0, -1):
                    w = text[i:i + L]
                    if w in self.dict_words:
                        if self._keep(w):
                            out.append(w)
                        i += L
                        break
                else:
                    i += 1
            elif ch.isascii() and ch.isalpha():
                m = _LATIN.match(text, i)
                w = m.group(0).rstrip(".-")
                if self._keep(w):
                    out.append(w)
                i = m.end()
            else:
                i += 1
        return out

    # ------------------------------------------------------------------ queries
    def _query_index(self, vocab):
        if self._qcache[0] != len(vocab):
            lower, multi = {}, {}
            for i, w in enumerate(vocab.text):
                lower.setdefault(w.lower(), i)
                if not _CJK.search(w):
                    multi.setdefault(tuple(w.lower().split()), i)
            maxw = max((len(k) for k in multi), default=1)
            self._qcache = (len(vocab), lower, (multi, maxw))
        return self._qcache[1], self._qcache[2]

    def query_terms(self, q, vocab):
        """Ids of the known terms in a query (unknown words are ignored)."""
        lower, (multi, maxw) = self._query_index(vocab)
        ids = []
        for phrase in _PHRASES.split(q or ""):
            phrase = phrase.strip()
            if not phrase:
                continue
            i = vocab.get(phrase)
            if i is None:
                i = lower.get(phrase.lower())
            if i is not None:
                ids.append(i)
                continue
            if _CJK.search(phrase):
                for w in self.words(phrase):
                    j = vocab.get(w)
                    if j is None:
                        j = lower.get(w.lower())
                    if j is not None:
                        ids.append(j)
                continue
            toks = phrase.lower().split()
            k = 0
            while k < len(toks):
                for L in range(min(maxw, len(toks) - k), 0, -1):
                    j = multi.get(tuple(toks[k:k + L]))
                    if j is not None:
                        ids.append(j)
                        k += L
                        break
                else:
                    k += 1
        return list(dict.fromkeys(ids))
