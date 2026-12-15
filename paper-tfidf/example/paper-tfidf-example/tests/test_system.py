"""The collection system: stream, graph service, database, restart from a snapshot, management and the
REST interface, on a short replay of a generated stream."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

from collector.api import make_handler
from collector.service import GraphService
from collector.settings import Config
from collector.sources import replay
from experiments.replay import new_engine
from synth import generate

SEED, SCALE, DAYS = 7, 0.1, 90


def make_service(folder, **over):
    cfg = Config(data=folder, seed=SEED, **over)
    cfg.save()
    return GraphService(cfg)


def fill(svc):
    replay.append(svc.stream, SEED, SCALE, DAYS, log=lambda *a: None)


def table_rows(svc):
    c = svc.store._conn()
    out = {}
    for t, key in (("items", "id"), ("terms", "id"), ("item_keywords", "item, term"), ("cooccurrence", "t, u"),
                   ("links", "src, dst"), ("fulltext", "term, item")):
        out[t] = [tuple(r) for r in c.execute(f"SELECT * FROM {t} ORDER BY {key}")]
    out["day_stats"] = [tuple(r) for r in c.execute(            # without the timings, which vary
        "SELECT day, date, items, collection, drifted, rechecked, changed FROM day_stats ORDER BY day")]
    return out


class ReplayThroughTheSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.svc = make_service(os.path.join(cls.tmp.name, "a"))
        fill(cls.svc)
        cls.svc.consume()
        cls.svc.snapshot()

    @classmethod
    def tearDownClass(cls):
        cls.svc.close()
        cls.tmp.cleanup()

    def test_same_graph_as_the_experiments(self):
        """The stream, processing and service layers add nothing to the method: the graph equals the one
        that the experiments' replay builds from the same items."""
        C = generate(SEED, SCALE)
        eng = new_engine(C, None, SEED, keep_initial=False)
        n = int(np.searchsorted(C.day, DAYS))
        for j in range(n):
            while eng.days_closed < C.day[j]:
                eng.end_of_day(eng.days_closed)
            it = C.items[j]
            eng.insert(int(C.src[j]), it["title"], it["tags"], it["body"], day=int(C.day[j]))
        eng.end_of_day(eng.days_closed)
        a = self.svc.eng
        self.assertEqual(a.n_items, n)
        self.assertEqual(a.days_closed, eng.days_closed)
        self.assertTrue(all(np.array_equal(a.kw_terms(d), eng.kw_terms(d)) and
                            np.array_equal(a.kw_weights(d), eng.kw_weights(d)) for d in range(n)))
        self.assertEqual(a.links, eng.links)
        self.assertTrue(np.array_equal(a.dup[:n], eng.dup[:n]))
        self.assertTrue(np.array_equal(a.part[:n], eng.part[:n]))
        self.assertTrue(np.array_equal(a.label[: a.V], eng.label[: eng.V]))

    def test_tables_hold_the_graph(self):
        """The six tables hold what the engine holds in memory."""
        eng, c = self.svc.eng, self.svc.store._conn()
        n = eng.n_items
        alive = np.flatnonzero(eng.alive[:n])
        count = lambda q: c.execute(q).fetchone()[0]
        self.assertEqual(count("SELECT COUNT(*) FROM items"), len(alive))
        self.assertEqual(count("SELECT COUNT(*) FROM item_keywords"), int(eng.kwn[:n][alive].sum()))
        self.assertEqual(count("SELECT COUNT(*) FROM links"), sum(len(eng.links[d]) for d in range(n)))
        self.assertEqual(count("SELECT COUNT(*) FROM cooccurrence"), eng.cooc.n_pairs())
        self.assertEqual(count("SELECT COUNT(*) FROM fulltext"), sum(len(eng.terms_of(d)) for d in alive))
        self.assertEqual(count("SELECT COUNT(*) FROM day_stats"), eng.days_closed)
        d = int(alive[-1])
        rows = [tuple(r) for r in c.execute("SELECT term, weight FROM item_keywords WHERE item = ? ORDER BY term", (d,))]
        self.assertEqual(rows, sorted(zip(eng.kw_terms(d).tolist(), eng.kw_weights(d).tolist())))
        dup = int(np.flatnonzero(eng.dup[:n] >= 0)[0])
        row = self.svc.store.item(dup)
        self.assertIsNone(row["body"])
        self.assertEqual(row["dup_of"], int(eng.dup[dup]))
        self.assertIsInstance(json.loads(row["added"]), list)
        parts = c.execute("SELECT part, COUNT(*), MAX(slot) FROM items GROUP BY part").fetchall()
        self.assertTrue(all(cnt == mx + 1 for _, cnt, mx in parts))      # partitions fill slots in order

    def test_service_layer(self):
        svc = self.svc
        r = svc.search("artificial intelligence")
        self.assertIn("artificial intelligence", r["terms"])
        self.assertGreater(r["total"], 0)
        ids = [x["id"] for x in r["results"]]
        self.assertTrue(all(svc.eng.dup[d] < 0 for d in ids))            # duplicates folded into originals
        it = svc.item(ids[0])
        self.assertEqual(it["id"], ids[0])
        self.assertTrue(it["keywords"] and it["links"])
        g = svc.item_graph(ids[0])
        self.assertEqual(g["center"], f"i{ids[0]}")
        self.assertGreater(len(g["edges"]), len(it["keywords"]))
        t = svc.topics()
        self.assertGreaterEqual(len(t["communities"]), 10)
        top = svc.topic(t["communities"][0]["label"], limit=5)
        self.assertEqual(len(top["items"]), 5)
        srcs = svc.sources()
        self.assertEqual(len(srcs), 36)
        big = max(srcs, key=lambda s: s["items"])
        self.assertTrue(any(x["text"].startswith(big["name"].split()[0]) for x in big["template_terms"]))
        self.assertEqual(svc.suggest("artif")[0]["text"], "artificial intelligence")


class RestartFromSnapshot(unittest.TestCase):
    def test_crash_after_snapshot(self):
        """A service that stops after its snapshot (with later batches in the database) and restarts from
        the snapshot ends with the same graph and the same rows as one that never stopped."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            a = make_service(os.path.join(tmp, "a"), batch_items=200)
            fill(a)
            a.consume()
            b = make_service(os.path.join(tmp, "b"), batch_items=200)
            fill(b)
            total = b.stream.last()
            b.consume(max_entries=total // 2)
            b.snapshot()
            b.consume(max_entries=total // 4)                # written to the database, not in the snapshot
            self.assertEqual(b.store.meta("stream_pos"), total // 2 + total // 4)
            b.close()
            c = GraphService(Config.load(os.path.join(tmp, "b")))    # restart: snapshot + stream
            self.assertEqual(c.pos, total // 2)
            c.consume()
            n = a.eng.n_items
            self.assertEqual(c.eng.n_items, n)
            self.assertEqual(a.eng.links, c.eng.links)
            self.assertTrue(all(np.array_equal(a.eng.kw_terms(d), c.eng.kw_terms(d)) for d in range(n)))
            self.assertEqual(table_rows(a), table_rows(c))
            a.close()
            c.close()


class Management(unittest.TestCase):
    def test_delete_and_retire(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            svc = make_service(os.path.join(tmp, "m"))
            fill(svc)
            svc.consume()
            eng = svc.eng
            n = eng.n_items
            dups = np.flatnonzero(eng.dup[:n] >= 0)
            orig = int(eng.dup[dups[0]])
            reposts = np.flatnonzero(eng.dup[:n] == orig).tolist()
            svc.stream.append("delete", {"items": [orig]})
            svc.consume()
            self.assertFalse(eng.alive[orig])
            self.assertIsNone(svc.store.item(orig))
            first = svc.store.item(reposts[0])
            self.assertIsNone(first["dup_of"])                      # the first repost became the original
            self.assertTrue(first["body"])
            for j in reposts[1:]:
                self.assertEqual(svc.store.item(j)["dup_of"], reposts[0])
            ids = svc.retire_candidates(30)
            self.assertGreater(len(ids), 0)
            cut = eng.time[:n][eng.alive[:n]].max() - 30 * 86400
            self.assertTrue(all(eng.time[d] < cut for d in ids))
            svc.stream.append("retire", {"items": ids})
            svc.consume()
            self.assertEqual(svc.cold.count(), len(ids))
            rows = [json.loads(r[0]) for r in svc.cold._conn().execute("SELECT row FROM items")]
            self.assertTrue(any(r["dup_of"] is not None for r in rows))
            self.assertTrue(all(r["body"] for r in rows))           # reposts keep their full text
            self.assertIsNone(svc.store.item(ids[0]))
            self.assertEqual(svc.store.counts()["items"], int(eng.alive[:n].sum()))
            svc.close()


class StreamAppends(unittest.TestCase):
    def test_interrupted_replay_appends_nothing(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            svc = make_service(os.path.join(tmp, "s"))

            def broken():
                for i, e in enumerate(replay.entries(SEED, 0.02, 30)):
                    if i == 100:
                        raise KeyboardInterrupt
                    yield e
            with self.assertRaises(KeyboardInterrupt):
                svc.stream.append_all(broken())
            self.assertEqual(svc.stream.last(), 0)
            svc.close()

    def test_one_url_once(self):
        """Writers in several threads, each with its own connection, append one URL once."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            svc = make_service(os.path.join(tmp, "u"))
            got = []

            def worker():
                got.append(svc.stream.append("item", {"source": "s", "title": "t"}, url="http://x.invalid/a"))
                svc.stream.close()
            ts = [threading.Thread(target=worker) for _ in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(sum(p is not None for p in got), 1)
            self.assertEqual(svc.stream.last(), 1)
            svc.close()


class RestInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.svc = make_service(os.path.join(cls.tmp.name, "api"))
        fill(cls.svc)
        cls.svc.consume()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.svc))
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.svc.close()
        cls.tmp.cleanup()

    def call(self, path, method="GET", body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers=headers or {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_reads(self):
        st, s = self.call("/api/stats")
        self.assertEqual((st, s["items"]), (200, self.svc.eng.N))
        st, r = self.call("/api/search?q=artificial%20intelligence&mode=graph&limit=3")
        self.assertEqual((st, len(r["results"])), (200, 3))
        d = r["results"][0]["id"]
        self.assertEqual(self.call(f"/api/items/{d}")[1]["id"], d)
        self.assertEqual(self.call(f"/api/items/{d}/graph")[0], 200)
        st, t = self.call("/api/topics")
        self.assertEqual(self.call(f"/api/topics/{t['communities'][0]['label']}")[0], 200)
        self.assertEqual(len(self.call("/api/sources")[1]), 36)
        self.assertIn("days", self.call("/api/maintenance?days=5")[1])
        self.assertEqual(self.call("/api/items/99999999")[0], 404)
        self.assertEqual(self.call("/api/search?q=x&mode=nonsense")[0], 400)
        with urllib.request.urlopen(self.base + "/") as r:
            self.assertIn(b"Data collection console", r.read())
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + "/static/../api.py")

    def test_writes_go_through_the_stream(self):
        n0 = self.svc.eng.N
        st, r = self.call("/api/items", "POST", {"source": "manual", "name": "Manual entry", "type": "NEWS",
                                                  "title": "artificial intelligence pilot", "body": "test item",
                                                  "url": "http://example.invalid/1"})
        self.assertEqual(st, 202)
        self.assertEqual(self.call("/api/items", "POST", {"source": "manual", "title": "again",
                                                          "url": "http://example.invalid/1"})[1]["accepted"], False)
        self.assertEqual(self.call("/api/items", "POST", {"title": "no source"})[0], 400)
        self.svc.consume()
        self.assertEqual(self.svc.eng.N, n0 + 1)
        d = self.svc.eng.n_items - 1
        self.assertEqual(self.call(f"/api/items/{d}")[1]["source"]["name"], "Manual entry")
        self.assertEqual(self.call(f"/api/items/{d}", "DELETE")[0], 202)
        self.svc.consume()
        self.assertEqual(self.call(f"/api/items/{d}")[0], 404)
        st, a = self.call("/api/maintenance/audit", "POST")
        self.assertEqual(a["items"], self.svc.eng.N)

    def test_other_sites_are_refused(self):
        """A page on another site cannot post (no JSON, or its own origin), and a request that names
        another host (DNS rebinding) is refused."""
        last = self.svc.stream.last()
        item = {"source": "x", "title": "planted", "url": "http://example.invalid/2"}
        st, _ = self.call("/api/items", "POST", item, headers={"Content-Type": "text/plain"})
        self.assertEqual(st, 415)
        st, _ = self.call("/api/items", "POST", item, headers={"Content-Type": "application/json",
                                                               "Origin": "http://evil.example"})
        self.assertEqual(st, 403)
        st, _ = self.call("/api/items/1", "DELETE", headers={"Origin": "http://evil.example"})
        self.assertEqual(st, 403)
        st, _ = self.call("/api/stats", headers={"Host": "rebind.example:80"})
        self.assertEqual(st, 403)
        self.assertEqual(self.svc.stream.last(), last)
        st, _ = self.call("/api/stats", headers={"Host": f"localhost:{self.httpd.server_port}"})
        self.assertEqual(st, 200)
        st, _ = self.call("/api/maintenance/audit", "POST", {}, headers={
            "Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.httpd.server_port}"})
        self.assertEqual(st, 200)


if __name__ == "__main__":
    unittest.main()
