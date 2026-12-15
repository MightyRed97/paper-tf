"""Graph layer (Section 6.1 of the paper): the graph engine process.

The service consumes the stream in arrival order and runs Algorithm 1 on it: each item is processed,
inserted and linked; when the first item of a new day arrives, or a close_day entry, the end-of-day
step runs for the days before it (full-text postings, lazy refresh, label propagation). Each batch of
changes is written to the database in one transaction with the stream position it reflects, and a
snapshot of the engine is kept every night. After a restart the service loads the snapshot and
replays the stream after it, which reproduces the same state because every step is deterministic
given the arrival order and the seed.

The methods at the end serve the REST interface (api.py) from the graph in memory and the database.
"""
import datetime as dt
import hashlib
import json
import os
import pickle
import threading
import time
import traceback

import numpy as np

from kpgraph import KPGraph, rrf
from .objects import Objects
from .processing import Processor
from .segment import Segmenter
from .storage import Cold, Store
from .stream import Stream

SNAPSHOT_VERSION = 1


class GraphService:
    def __init__(self, cfg):
        self.cfg = cfg
        os.makedirs(cfg.data, exist_ok=True)
        self.tz = dt.timezone(dt.timedelta(hours=cfg.tz_hours))
        self.stream = Stream(cfg.stream_db)
        self.store = Store(cfg.graph_db)
        self.cold = Cold(cfg.cold_db)
        self.objects = Objects(cfg.objects_dir)
        self.seg = Segmenter(cfg.userdict, cfg.stopwords, cfg.use_jieba)
        self.sources_cfg = cfg.sources()
        self.proc = Processor(self.sources_cfg, self.seg, self.objects)
        self.lock = threading.RLock()
        self.pending = {}            # item id -> (Item, stream position), inserted since the last flush
        self.refresh = {}            # item id -> Item whose stored body must be written again
        self.day_rows = []
        self.errors = []
        self.warnings = []
        self._snap_due = False
        self._load()

    # ------------------------------------------------------------------ state
    def _fingerprint(self):
        """Inputs that decide how items are processed: a snapshot made with others is stale."""
        h = hashlib.sha1()
        for p in (self.cfg.userdict, self.cfg.stopwords):
            if p and os.path.exists(p):
                with open(p, "rb") as f:
                    h.update(f.read())
        h.update(json.dumps({k: v.get("template") for k, v in sorted(self.sources_cfg.items())},
                            sort_keys=True).encode())
        h.update(json.dumps(self.cfg.params, sort_keys=True).encode())
        h.update(self.seg.backend.encode())
        return h.hexdigest()

    def _load(self):
        path = self.cfg.snapshot_file
        st = None
        if os.path.exists(path):
            with open(path, "rb") as f:
                st = pickle.load(f)
            if st.get("version") != SNAPSHOT_VERSION:
                raise RuntimeError(f"{path} was written by another version; remove it to rebuild from the stream")
            if self.store.meta("stream_pos", 0) < st["pos"]:
                self.warnings.append("the database is older than the snapshot (was graph.db replaced?): the graph "
                                     "is rebuilt from the stream")
                st = None
        if st is not None:
            self.eng, self.pos, self.start = st["engine"], st["pos"], st["start"]
            self.proc.vocabs = st["vocabs"]
            self.snap_days, self.snap_time = st["days"], st["time"]
            if st.get("fingerprint") != self._fingerprint():
                self.warnings.append("the dictionary, stop words, templates, parameters or segmenter changed since "
                                     "the snapshot; old items keep their keyword points until the collection is "
                                     "rebuilt from the stream (remove snapshot.pkl and graph.db, then run)")
        else:
            self.eng = KPGraph(self.cfg.params, seed=self.cfg.seed, track=True)
            self.pos, self.start, self.snap_days, self.snap_time = 0, None, 0, None
        if self.stream.last() < self.pos:
            self.warnings.append("the stream ends before the position the graph has reached (was stream.db "
                                 "replaced?): new entries would be skipped; restore the stream or rebuild the "
                                 "collection")
        self.eng.track = True
        self.eng.ch.clear()

    def snapshot(self):
        """Write the engine state with the stream position it reflects (atomically)."""
        with self.lock:
            self.flush()
            st = dict(version=SNAPSHOT_VERSION, engine=self.eng, pos=self.pos, start=self.start,
                      vocabs=self.proc.vocabs, days=self.eng.days_closed, time=time.time(),
                      fingerprint=self._fingerprint())
            tmp = self.cfg.snapshot_file + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(st, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, self.cfg.snapshot_file)
            self.snap_days, self.snap_time = self.eng.days_closed, st["time"]
            self._snap_due = False

    def close(self):
        """Close this thread's database connections."""
        self.stream.close()
        self.store.close()
        self.cold.close()

    def flush(self):
        """Write the changes since the last flush, and the stream position, in one transaction."""
        with self.lock:
            meta = dict(start_date=self.start, segmenter=self.seg.backend)
            self.store.write(self.eng, self.pending, self.pos, meta, self.day_rows, self.refresh)
            self.eng.ch.clear()
            self.pending, self.refresh, self.day_rows = {}, {}, []

    # ------------------------------------------------------------------ days
    def _date(self, ts):
        return dt.datetime.fromtimestamp(ts, self.tz).date()

    def day_of(self, ts):
        d = self._date(ts)
        if self.start is None:
            self.start = d.isoformat()
        return (d - dt.date.fromisoformat(self.start)).days

    def date_of_day(self, k):
        return (dt.date.fromisoformat(self.start) + dt.timedelta(days=int(k))).isoformat() if self.start else ""

    def fmt_time(self, ts):
        return dt.datetime.fromtimestamp(float(ts), self.tz).strftime("%Y-%m-%d %H:%M")

    def _close_until(self, day):
        """Run the end-of-day step for every day before `day` that is still open."""
        eng = self.eng
        while eng.days_closed < day:
            k = eng.days_closed
            eng.end_of_day(k)
            st = eng.stats
            self.day_rows.append((k, self.date_of_day(k), st["day_items"][-1], st["day_N"][-1], st["day_drift"][-1],
                                  st["day_recheck"][-1], st["day_changed"][-1], st["day_ins"][-1],
                                  st["day_maint"][-1], st["lpa_time"][-1]))
            if (eng.days_closed - self.snap_days >= self.cfg.snapshot_days
                    and time.time() - (self.snap_time or 0) >= 60 * self.cfg.snapshot_minutes):
                self._snap_due = True

    # ------------------------------------------------------------------ consuming the stream
    def consume(self, max_entries=None):
        """Apply the stream entries after the current position; returns how many were applied."""
        n = 0
        while max_entries is None or n < max_entries:
            k = self.cfg.batch_items if max_entries is None else min(self.cfg.batch_items, max_entries - n)
            rows = self.stream.read(self.pos, k)
            if not rows:
                break
            with self.lock:
                for pos, ts, kind, data in rows:
                    try:
                        self._apply(ts, kind, data, pos)
                    except Exception as e:          # a bad entry is skipped, the same way on every replay
                        self.errors.append(dict(pos=pos, kind=kind, error=f"{type(e).__name__}: {e}"))
                        if len(self.errors) > 200:
                            self.errors = self.errors[-200:]
                        if os.environ.get("KPGRAPH_DEBUG"):
                            traceback.print_exc()
                    self.pos = pos
                self.flush()
                if self._snap_due:
                    self.snapshot()
            n += len(rows)
        return n

    def _apply(self, ts, kind, data, pos):
        eng = self.eng
        if kind == "item":
            it = self.proc.process(data)
            src = eng.add_source(it.source, it.name, it.stype)
            day = self.day_of(ts)
            self._close_until(day)
            day = max(day, eng.days_closed)
            d = eng.insert_words(src, it.words["title"], it.words["tags"], it.words["body"], day=day, t=ts)
            self.pending[d] = (it, pos)
        elif kind == "close_day":
            if self.start is not None:
                self._close_until((dt.date.fromisoformat(data["date"]) - dt.date.fromisoformat(self.start)).days + 1)
        elif kind == "delete":
            for d in data["items"]:
                self._delete(int(d))
        elif kind == "retire":
            for d in data["items"]:
                self._retire(int(d))
        elif kind == "sources":
            for s in data["sources"]:
                eng.add_source(s["key"], s.get("name"), s.get("type"))
        elif kind == "vocab":
            self.proc.add_vocab(data["name"], data["words"])
            if eng.V == 0:                      # term numbers as in the generator (see `replay`)
                eng.add_terms(data["words"])
        else:
            raise ValueError(f"unknown entry kind {kind!r}")

    def _item_of(self, d):
        """The processed item d, from the current batch or by processing its stream entry again."""
        if d in self.pending:
            return self.pending[d][0]
        row = self.store.item(d)
        if row is None:
            return None
        e = self.stream.get(row["stream_pos"])
        return self.proc.process(e[3]) if e else None

    def _delete(self, d):
        eng = self.eng
        if d >= eng.n_items or not eng.alive[d]:
            return
        reposts = np.flatnonzero((eng.dup[: eng.n_items] == d) & eng.alive[: eng.n_items]).tolist()
        eng.delete(d)
        for j in reposts:                       # their stored body referred to d
            it = self._item_of(j)
            if it is not None:
                self.refresh[j] = it

    def _retire(self, d):
        eng = self.eng
        if d >= eng.n_items or not eng.alive[d]:
            return
        if d in self.pending:
            self.flush()
        row = self.store.item(d)
        if row is not None:
            if row["body"] is None:                     # a near-duplicate keeps its full text in cold storage
                it = self._item_of(d)
                row["body"] = it.body if it is not None else None
            kws = [[eng.vocab.text[t], w] for t, w in zip(eng.kw_terms(d).tolist(), eng.kw_weights(d).tolist())]
            self.cold.put(row, kws)
        self._delete(d)

    # ------------------------------------------------------------------ the service layer
    def _src(self, d):
        s = self.eng.sources[int(self.eng.src[d])]
        return dict(id=int(self.eng.src[d]), name=s["name"], type=s["type"])

    def _keywords(self, d, k=None):
        eng = self.eng
        kt, kw = eng.kw_terms(d).tolist(), eng.kw_weights(d).tolist()
        out = [dict(term=t, text=eng.vocab.text[t], weight=round(w, 4), community=int(eng.label[t]))
               for t, w in zip(kt, kw)]
        return out[:k] if k else out

    def _titles(self, ids):
        rows = self.store.items(ids)
        for d in ids:
            if d not in rows and d in self.pending:
                it = self.pending[d][0]
                rows[d] = dict(id=d, title=it.title, url=it.url)
        return rows

    def _reposts(self, d):
        eng = self.eng
        return [int(j) for j in np.flatnonzero(eng.dup[: eng.n_items] == d) if eng.alive[j]]

    def _card(self, d, row, score=None):
        eng = self.eng
        reps = self._reposts(d)
        return dict(id=d, title=(row or {}).get("title", f"item {d}"), url=(row or {}).get("url", ""),
                    time=self.fmt_time(eng.time[d]), source=self._src(d), keywords=self._keywords(d, 6),
                    score=None if score is None else round(float(score), 5),
                    reposts=[dict(id=j, source=self._src(j)["name"]) for j in reps])

    def stats(self):
        with self.lock:
            s = self.eng.summary()
            s.update(stream_pos=self.pos, stream_last=self.stream.last(), start_date=self.start,
                     last_day=self.date_of_day(self.eng.days_closed - 1) if self.eng.days_closed else "",
                     segmenter=self.seg.backend, warnings=self.warnings, errors=len(self.errors),
                     snapshot_days=self.snap_days, cold_items=self.cold.count())
            return s

    def search(self, q, mode="fused", limit=20, offset=0):
        """Free-text search. fused: BM25 and graph search by reciprocal rank fusion, Eq. (16); graph:
        Eq. (15); bm25: the full-text index alone. Near-duplicates are shown once, under their original."""
        with self.lock:
            eng = self.eng
            terms = [t for t in self.seg.query_terms(q, eng.vocab) if t < eng.V and eng.df[t] > 0]
            out = dict(query=q, mode=mode, terms=[eng.vocab.text[t] for t in terms], total=0, results=[])
            if not terms:
                return out
            if mode == "bm25":
                ids, sc = eng.full.search(terms, 1000)
            elif mode == "graph":
                ids, sc = eng.graph_search(terms, topn=1000)
            else:
                ids, sc = rrf([eng.full.search(terms, 1000)[0], eng.graph_search(terms, topn=1000)[0]],
                              k=eng.cfg["k_rrf"], topn=1000, scores=True)
            seen, roots = set(), []
            for d, s in zip(ids.tolist(), sc.tolist()):
                r = int(eng.dup[d]) if eng.dup[d] >= 0 else d
                if r not in seen and eng.alive[r]:
                    seen.add(r)
                    roots.append((r, s))
            page = roots[offset:offset + limit]
            rows = self._titles([d for d, _ in page])
            out.update(total=len(roots), results=[self._card(d, rows.get(d), s) for d, s in page])
            return out

    def suggest(self, prefix, limit=12):
        """Known terms that start with (or, for Chinese, contain) the prefix, most frequent first."""
        with self.lock:
            eng = self.eng
            p = prefix.strip().lower()
            if not p:
                return []
            df = eng.df
            hits = [(int(df[i]), w) for i, w in enumerate(eng.vocab.text)
                    if df[i] > 0 and (w.lower().startswith(p) or (not p.isascii() and p in w))]
            hits.sort(key=lambda x: (-x[0], x[1]))
            return [dict(text=w, df=n) for n, w in hits[:limit]]

    def item(self, d):
        with self.lock:
            eng = self.eng
            if d < 0 or d >= eng.n_items or not eng.alive[d]:
                return None
            row = self.store.item(d)
            if row is None and d in self.pending:
                it = self.pending[d][0]
                row = dict(title=it.title, tags=it.tags, body=it.body, url=it.url, published=it.published,
                           added=None, labels=json.dumps(it.labels) if it.labels else None)
            row = row or {}
            body, added, original = row.get("body"), None, None
            dup = int(eng.dup[d])
            if dup >= 0:
                orow = self.store.item(dup) or {}
                body = orow.get("body") or ""
                added = json.loads(row["added"]) if row.get("added") else []
                original = dict(id=dup, title=orow.get("title", ""), source=self._src(dup))
            lk = sorted(eng.links[d].items(), key=lambda x: -x[1])
            titles = self._titles([j for j, _ in lk])
            kset = set(eng.kw_terms(d).tolist())
            links = []
            for j, r in lk:
                shared = [eng.vocab.text[t] for t in eng.kw_terms(j).tolist() if t in kset]
                links.append(dict(id=j, r=round(r, 4), title=titles.get(j, {}).get("title", f"item {j}"),
                                  source=self._src(j)["name"], time=self.fmt_time(eng.time[j]), shared=shared,
                                  duplicate=bool(eng.dup[j] == d or eng.dup[d] == j)))
            B = eng.cfg["block"]
            req = [d] + [j for j, _ in lk[:10]]
            return dict(id=d, title=row.get("title", ""), tags=row.get("tags", ""), body=body, added=added,
                        url=row.get("url", ""), published=row.get("published", ""), time=self.fmt_time(eng.time[d]),
                        day=int(eng.day[d]), source=self._src(d), original=original,
                        reposts=[dict(id=j, source=self._src(j)["name"], time=self.fmt_time(eng.time[j]))
                                 for j in self._reposts(d)],
                        keywords=self._keywords(d), links=links,
                        scores=dict(s_K=round(float(eng.sK[d]), 4), s_K1=round(float(eng.sK1[d]), 4)),
                        storage=dict(partition=int(eng.part[d]), slot=int(eng.slot[d]), block=int(eng.slot[d]) // B,
                                     blocks_community=len({(int(eng.part[i]), int(eng.slot[i]) // B) for i in req}),
                                     blocks_arrival=len({i // B for i in req}), request_items=len(req)),
                        labels=json.loads(row["labels"]) if row.get("labels") else None)

    def item_graph(self, d, links=10):
        """The item, its keyword points and its strongest links as a small graph for the console."""
        with self.lock:
            eng = self.eng
            if d < 0 or d >= eng.n_items or not eng.alive[d]:
                return None
            lk = sorted(eng.links[d].items(), key=lambda x: -x[1])[:links]
            titles = self._titles([d] + [j for j, _ in lk])
            nodes = [dict(id=f"i{d}", kind="item", item=d, label=titles.get(d, {}).get("title", f"item {d}"),
                          source=self._src(d)["name"])]
            edges = []
            kw = dict(zip(eng.kw_terms(d).tolist(), eng.kw_weights(d).tolist()))
            for t, w in kw.items():
                nodes.append(dict(id=f"k{t}", kind="keyword", term=t, label=eng.vocab.text[t],
                                  community=int(eng.label[t])))
                edges.append(dict(source=f"i{d}", target=f"k{t}", kind="keyword", weight=round(w, 4)))
            for j, r in lk:
                nodes.append(dict(id=f"i{j}", kind="item", item=j, label=titles.get(j, {}).get("title", f"item {j}"),
                                  source=self._src(j)["name"]))
                edges.append(dict(source=f"i{d}", target=f"i{j}", kind="link", weight=round(r, 4)))
                for t, w in zip(eng.kw_terms(j).tolist(), eng.kw_weights(j).tolist()):
                    if t in kw:
                        edges.append(dict(source=f"i{j}", target=f"k{t}", kind="keyword", weight=round(w, 4)))
            return dict(center=f"i{d}", nodes=nodes, edges=edges)

    def _placements(self):
        """Items placed per partition and day, as a dict label -> daily counts."""
        eng = self.eng
        n = eng.n_items
        alive = eng.alive[:n]
        part, day = eng.part[:n][alive], eng.day[:n][alive]
        days = int(day.max()) + 1 if len(day) else 0
        out = {}
        if days:
            for p in np.unique(part).tolist():
                out[int(p)] = np.bincount(day[part == p], minlength=days)
        return out, days

    @staticmethod
    def _hot(series):
        """The hot rule of Section 5.7 on a daily series: at least 30 items in the last seven days and at
        least three times the weekly mean of the four weeks before. Returns (now, first day flagged)."""
        c = np.r_[0, np.cumsum(series)]
        first, now = -1, False
        for d in range(35, len(series)):
            w7 = c[d + 1] - c[d - 6]
            base = (c[d - 6] - c[d - 34]) / 4.0
            if w7 >= 30 and w7 >= 3 * max(base, 1.0):
                if first < 0:
                    first = d
                now = d == len(series) - 1
        return now, first

    def topics(self):
        """Keyword communities with their strongest keyword points, items and the hot rule."""
        with self.lock:
            eng = self.eng
            comms = eng.communities()
            place, days = self._placements()
            out = []
            for g, ts in comms.items():
                s = place.get(g, np.zeros(days, np.int64))
                c = np.r_[0, np.cumsum(s)]
                D = days - 1
                w7 = int(c[D + 1] - c[max(D - 6, 0)]) if days else 0
                base = float((c[max(D - 6, 0)] - c[max(D - 34, 0)]) / 4.0) if days else 0.0
                now, first = self._hot(s)
                out.append(dict(label=g, name=", ".join(eng.vocab.text[t] for t in ts[:3]),
                                keywords=[eng.vocab.text[t] for t in ts[:10]], size=len(ts), items=int(s.sum()),
                                week=w7, base=round(base, 1), hot=bool(now),
                                first_hot=self.date_of_day(first) if first >= 0 else None))
            out.sort(key=lambda x: -x["items"])
            general = int(place.get(-1, np.zeros(1)).sum())
            other = int(sum(v.sum() for k, v in place.items() if k >= 0 and k not in comms))
            return dict(communities=out, general_items=general, earlier_partition_items=other,
                        last_day=self.date_of_day(days - 1) if days else "")

    def topic(self, g, limit=30, offset=0):
        with self.lock:
            eng = self.eng
            ts = eng.communities().get(g)
            if ts is None:
                return None
            kf = eng.cooc.kf
            rows = self.store.partition(g, limit, offset)
            return dict(label=g, keywords=[dict(text=eng.vocab.text[t], n=int(kf[t])) for t in ts[:30]],
                        size=len(ts), items=[self._card(r["id"], r) for r in rows if eng.alive[r["id"]]],
                        total=int(((eng.part[: eng.n_items] == g) & eng.alive[: eng.n_items]).sum()))

    def sources(self):
        with self.lock:
            eng = self.eng
            out = []
            for s in range(eng.S):
                tt = eng.template_terms(s, 8)
                out.append(dict(id=s, key=eng.sources[s]["key"], name=eng.sources[s]["name"],
                                type=eng.sources[s]["type"], items=int(eng.Ns[s]),
                                template_terms=[dict(text=eng.vocab.text[t], coverage=round(c, 3), b=round(b, 3))
                                                for t, c, b in tt]))
            return out

    def maintenance(self, days=60):
        with self.lock:
            return dict(summary=self.stats(), days=self.store.day_stats(days), errors=self.errors[-20:])

    def retire_candidates(self, days):
        """Items past the retention period (older than the newest item by `days`) none of whose links
        leads to an item still in use, i.e. a newer item (Section 5.7)."""
        with self.lock:
            eng = self.eng
            n = eng.n_items
            alive = eng.alive[:n]
            if not alive.any():
                return []
            t = eng.time[:n]
            cut = t[alive].max() - days * 86400.0
            old = np.flatnonzero(alive & (t < cut)).tolist()
            return [d for d in old if all(not eng.alive[j] or eng.time[j] < cut for j in eng.links[d])]

    def audit(self):
        """Agreement of the maintained keyword sets with a recomputation (slow on a large collection)."""
        with self.lock:
            t0 = time.perf_counter()
            r = self.eng.audit()
            r["seconds"] = round(time.perf_counter() - t0, 2)
            return r
