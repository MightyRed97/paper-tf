"""Storage layer (Section 6.2 of the paper): the graph persisted in six tables, in SQLite here instead
of PostgreSQL.

- items: source, time, URL, partition, duplicate reference, body or reference, boundary scores. The
  table is clustered by (partition, slot): the items of one keyword community lie together in their
  insertion order, the SQLite counterpart of a list-partitioned table clustered by insertion order.
- terms: df(t), n(t), reference IDF and community label of every term (keyword points have n(t) > 0).
- item_keywords: the data-keyword edges with their weights w(t,d).
- cooccurrence: the counts n(t,u) behind the associations.
- links: the directed link lists of the items.
- fulltext: the postings of the full-text index, with the counts per field.

The graph engine is the only writer. Each batch of changes is written in one transaction together
with the stream position it reflects, and every write is an upsert, so replaying stream entries after
a restart writes the same rows again.
"""
import json
import sqlite3
import threading
from collections import Counter

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sources (id INTEGER PRIMARY KEY, key TEXT UNIQUE, name TEXT, type TEXT);
CREATE TABLE IF NOT EXISTS items (
    part INTEGER NOT NULL,          -- storage partition = keyword community at insertion, -1 = general
    slot INTEGER NOT NULL,          -- position in the partition (block = slot / 32)
    id INTEGER NOT NULL,
    source INTEGER, ts REAL, day INTEGER, url TEXT, published TEXT,
    title TEXT, tags TEXT,
    body TEXT,                      -- NULL for a near-duplicate: see dup_of and added
    dup_of INTEGER,                 -- the original of a near-duplicate
    added TEXT,                     -- JSON: body words of the duplicate that the original lacks
    s_k REAL, s_k1 REAL,            -- boundary scores of Eq. (11)
    stream_pos INTEGER, raw TEXT, labels TEXT,
    PRIMARY KEY (part, slot)
) WITHOUT ROWID;
CREATE UNIQUE INDEX IF NOT EXISTS items_id ON items (id);
CREATE TABLE IF NOT EXISTS terms (id INTEGER PRIMARY KEY, text TEXT, df INTEGER, n INTEGER, idf_ref REAL,
                                  label INTEGER);
CREATE TABLE IF NOT EXISTS item_keywords (item INTEGER, term INTEGER, weight REAL,
                                          PRIMARY KEY (item, term)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS item_keywords_term ON item_keywords (term);
CREATE TABLE IF NOT EXISTS cooccurrence (t INTEGER, u INTEGER, n INTEGER, PRIMARY KEY (t, u)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS links (src INTEGER, dst INTEGER, r REAL, PRIMARY KEY (src, dst)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS fulltext (term INTEGER, item INTEGER, n_title INTEGER, n_tags INTEGER,
                                     n_body INTEGER, PRIMARY KEY (term, item)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS day_stats (day INTEGER PRIMARY KEY, date TEXT, items INTEGER, collection INTEGER,
                                      drifted INTEGER, rechecked INTEGER, changed INTEGER, insert_s REAL,
                                      refresh_s REAL, lpa_s REAL);
"""

ITEM_COLS = ("part, slot, id, source, ts, day, url, published, title, tags, body, dup_of, added, s_k, s_k1, "
             "stream_pos, raw, labels")


class Store:
    def __init__(self, path):
        self.path = path
        self._local = threading.local()
        self._conn().executescript(SCHEMA)

    def _conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=60)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.row_factory = sqlite3.Row
            self._local.conn = c
        return c

    def close(self):
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None

    # ------------------------------------------------------------------ meta
    def meta(self, key, default=None):
        r = self._conn().execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    # ------------------------------------------------------------------ the batch write of the engine
    @staticmethod
    def body_and_added(eng, d, it):
        """Body of item d as stored: the text of an original, or for a near-duplicate a reference to its
        original (dup_of) and the body words the original lacks."""
        dup = int(eng.dup[d])
        if dup < 0:
            return it.body, None
        orig = set(eng.body_of(dup).tolist())
        add = []
        for w in it.words["body"]:
            t = eng.vocab.get(w)
            if t is not None and t not in orig and w not in add:
                add.append(w)
        return None, json.dumps(add, ensure_ascii=False)

    def write(self, eng, items, pos, meta, day_rows, refresh):
        """Write the engine's changes since the last flush in one transaction.

        items: item id -> (processing.Item, stream position) for the items inserted in the batch;
        refresh: item id -> processing.Item for near-duplicates whose original was deleted, whose body
        or added words are written again."""
        ch = eng.ch
        c = self._conn()
        voc = eng.vocab
        with c:
            c.executemany("INSERT OR REPLACE INTO sources (id, key, name, type) VALUES (?, ?, ?, ?)",
                          [(i, s["key"], s["name"], s["type"]) for i, s in enumerate(eng.sources)])
            rows, ft = [], []
            for d in ch.new_items:
                if d not in items or not eng.alive[d]:
                    continue
                it, spos = items[d]
                dup = int(eng.dup[d])
                body, added = self.body_and_added(eng, d, it)
                rows.append((int(eng.part[d]), int(eng.slot[d]), d, int(eng.src[d]), float(eng.time[d]),
                             int(eng.day[d]), it.url, it.published, it.title, it.tags, body,
                             dup if dup >= 0 else None, added, float(eng.sK[d]), float(eng.sK1[d]), spos, it.raw,
                             json.dumps(it.labels) if it.labels else None))
                cnt = {f: Counter(voc.get(w) for w in it.words[f]) for f in ("title", "tags", "body")}
                for t in eng.terms_of(d).tolist():
                    ft.append((t, d, cnt["title"].get(t, 0), cnt["tags"].get(t, 0), cnt["body"].get(t, 0)))
            c.executemany(f"INSERT OR REPLACE INTO items ({ITEM_COLS}) VALUES ({', '.join('?' * 18)})", rows)
            c.executemany("INSERT OR REPLACE INTO fulltext VALUES (?, ?, ?, ?, ?)", ft)
            changed = set(ch.items) - set(ch.new_items)
            c.executemany("UPDATE items SET s_k = ?, s_k1 = ?, dup_of = ? WHERE id = ?",
                          [(float(eng.sK[d]), float(eng.sK1[d]), int(eng.dup[d]) if eng.dup[d] >= 0 else None, d)
                           for d in changed if eng.alive[d]])
            for d, it in refresh.items():
                if eng.alive[d]:
                    body, added = self.body_and_added(eng, d, it)
                    c.execute("UPDATE items SET body = ?, added = ?, dup_of = ? WHERE id = ?",
                              (body, added, int(eng.dup[d]) if eng.dup[d] >= 0 else None, d))
            kw_ids = set(ch.new_items) | set(ch.items) | set(ch.deleted)
            c.executemany("DELETE FROM item_keywords WHERE item = ?", [(d,) for d in kw_ids])
            c.executemany("INSERT INTO item_keywords VALUES (?, ?, ?)",
                          [(d, t, w) for d in kw_ids if eng.alive[d]
                           for t, w in zip(eng.kw_terms(d).tolist(), eng.kw_weights(d).tolist())])
            c.executemany("DELETE FROM links WHERE src = ?", [(d,) for d in ch.links])
            c.executemany("INSERT INTO links VALUES (?, ?, ?)",
                          [(d, j, r) for d in ch.links for j, r in eng.links[d].items()])
            kf = eng.cooc.kf
            c.executemany("INSERT OR REPLACE INTO terms VALUES (?, ?, ?, ?, ?, ?)",
                          [(t, voc.text[t], int(eng.df[t]), int(kf[t]),
                            None if eng.idf_ref[t] != eng.idf_ref[t] else float(eng.idf_ref[t]), int(eng.label[t]))
                           for t in ch.terms])
            rows = eng.cooc.rows
            up, dl = [], []
            for t, u in ch.pairs:
                n = rows[t].get(u, 0)
                (up.append((t, u, n)) if n else dl.append((t, u)))
            c.executemany("INSERT OR REPLACE INTO cooccurrence VALUES (?, ?, ?)", up)
            c.executemany("DELETE FROM cooccurrence WHERE t = ? AND u = ?", dl)
            for d in ch.deleted:
                c.executemany("DELETE FROM fulltext WHERE term = ? AND item = ?",
                              [(t, d) for t in eng.terms_of(d).tolist()])
                c.execute("DELETE FROM items WHERE id = ?", (d,))
            c.executemany("INSERT OR REPLACE INTO day_stats VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", day_rows)
            meta = dict(meta, stream_pos=pos)
            c.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])

    # ------------------------------------------------------------------ reads for the service layer
    def item(self, d):
        r = self._conn().execute(f"SELECT {ITEM_COLS} FROM items WHERE id = ?", (d,)).fetchone()
        return dict(r) if r else None

    def items(self, ids):
        ids = [int(i) for i in ids]
        out = {}
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            q = (f"SELECT id, part, slot, source, ts, day, url, title, dup_of FROM items "
                 f"WHERE id IN ({','.join('?' * len(chunk))})")
            for r in self._conn().execute(q, chunk):
                out[r["id"]] = dict(r)
        return out

    def partition(self, part, limit=50, offset=0):
        """Items of one storage partition, newest first."""
        q = ("SELECT id, part, slot, source, ts, day, url, title, dup_of FROM items WHERE part = ? "
             "ORDER BY slot DESC LIMIT ? OFFSET ?")
        return [dict(r) for r in self._conn().execute(q, (part, limit, offset))]

    def day_stats(self, limit=60):
        q = "SELECT * FROM day_stats ORDER BY day DESC LIMIT ?"
        return [dict(r) for r in self._conn().execute(q, (limit,))][::-1]

    def counts(self):
        c = self._conn()
        return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("items", "terms", "item_keywords", "cooccurrence", "links", "fulltext")}

    def table_rows(self, table, where="", args=(), limit=20):
        q = f"SELECT * FROM {table} {where} LIMIT ?"
        return [dict(r) for r in self._conn().execute(q, (*args, limit))]


class Cold:
    """Cold storage for items past their retention period (Section 5.7): the item row and its keyword
    points, kept outside the graph."""

    def __init__(self, path):
        self.path = path
        self._local = threading.local()
        self._conn().execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, row TEXT, keywords TEXT)")

    def _conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=60)
            self._local.conn = c
        return c

    def put(self, row, keywords):
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO items VALUES (?, ?, ?)",
                      (row["id"], json.dumps(row, ensure_ascii=False), json.dumps(keywords, ensure_ascii=False)))

    def count(self):
        return self._conn().execute("SELECT COUNT(*) FROM items").fetchone()[0]

    def close(self):
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None
