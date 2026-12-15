"""The stream between the collection layer and the graph engine (the Redis stream of Fig. 3 of the paper),
kept as an append-only log in SQLite.

Every change of the collection enters the stream as an entry: collected items, deletions, retirements
to cold storage and the end of a day. The graph engine applies the entries in order and records the
position it has reached, so after a restart it loads its last snapshot and replays the entries after it.
"""
import json
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    pos  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts   REAL NOT NULL,                 -- arrival time (Unix seconds)
    kind TEXT NOT NULL,                 -- item, delete, retire, close_day, sources, vocab
    data TEXT NOT NULL                  -- JSON
);
CREATE TABLE IF NOT EXISTS seen (       -- URLs already collected, so that a page is not fetched twice
    url TEXT PRIMARY KEY,
    pos INTEGER
);
"""


class Stream:
    def __init__(self, path):
        self.path = path
        self._local = threading.local()
        self._conn().executescript(SCHEMA)

    def _conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = c
        return c

    def close(self):
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None

    def append(self, kind, data, ts=None, url=None):
        """Append one entry; with a url, skip it (and return None) if the URL was seen before."""
        return self.append_many([(kind, data, ts, url)])[0]

    @staticmethod
    def _append(c, kind, data, ts, url):
        if url is not None:                             # claim the URL first: the insert takes the write
            cur = c.execute("INSERT OR IGNORE INTO seen (url) VALUES (?)", (url,))   # lock, so two writers
            if cur.rowcount == 0:                       # cannot both append the same URL
                return None
        cur = c.execute("INSERT INTO entries (ts, kind, data) VALUES (?, ?, ?)",
                        (time.time() if ts is None else float(ts), kind,
                         json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
        pos = cur.lastrowid
        if url is not None:
            c.execute("UPDATE seen SET pos = ? WHERE url = ?", (pos, url))
        return pos

    def append_many(self, entries):
        """Append entries (kind, data, ts, url) in one transaction; returns their positions."""
        c = self._conn()
        with c:
            return [self._append(c, *e) for e in entries]

    def append_all(self, entries, log=None, every=10000):
        """Append an iterable of entries in one transaction: all of them, or none if interrupted.
        Returns the number appended."""
        c = self._conn()
        n = 0
        with c:
            for e in entries:
                n += self._append(c, *e) is not None
                if log and n % every == 0:
                    log(f"  {n:,} entries")
        return n

    def seen(self, url):
        return self._conn().execute("SELECT 1 FROM seen WHERE url = ?", (url,)).fetchone() is not None

    def read(self, after, limit=1000):
        """Entries after position `after`, in order: (pos, ts, kind, data)."""
        rows = self._conn().execute("SELECT pos, ts, kind, data FROM entries WHERE pos > ? ORDER BY pos LIMIT ?",
                                    (after, limit)).fetchall()
        return [(p, ts, k, json.loads(d)) for p, ts, k, d in rows]

    def get(self, pos):
        r = self._conn().execute("SELECT pos, ts, kind, data FROM entries WHERE pos = ?", (pos,)).fetchone()
        return None if r is None else (r[0], r[1], r[2], json.loads(r[3]))

    def last(self):
        r = self._conn().execute("SELECT MAX(pos) FROM entries").fetchone()
        return r[0] or 0

    def last_ts(self):
        r = self._conn().execute("SELECT ts FROM entries ORDER BY pos DESC LIMIT 1").fetchone()
        return r[0] if r else None
