"""Command line of the data collection system.

    python -m collector demo                 # a replayed collection in data/, then the console
    python -m collector init [--sources config/sources.example.json]
    python -m collector replay --seed 104 [--days 120] [--scale 1.0]
    python -m collector collect              # run the connectors of the configured sources once
    python -m collector import FOLDER --source KEY [--type ENT]
    python -m collector run                  # apply the stream to the graph, then write a snapshot
    python -m collector serve [--port 8000] [--collect]
    python -m collector search "drone delivery" [--mode fused|graph|bm25]
    python -m collector item ID | stats | topics | sources
    python -m collector delete ID
    python -m collector retire --days 365
    python -m collector demo-site            # the sample website of examples/site on port 8765

Every command takes --data DIR (default: data). Only one process at a time may run the graph engine of
a collection (run, serve, and the commands that read the graph); the lock file data/engine.lock says so.
"""
import argparse
import json
import os
import sys
import time

from .settings import ROOT, Config


class EngineLock:
    """An exclusive lock on data/engine.lock for as long as the process holds it."""

    def __init__(self, data):
        os.makedirs(data, exist_ok=True)
        self.f = open(os.path.join(data, "engine.lock"), "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            sys.exit(f"another process runs the graph engine of {data} (stop it, or use its REST interface)")


def open_service(a, lock=True):
    from .service import GraphService
    cfg = Config.load(a.data)
    if not os.path.exists(cfg.path("collection.json")):
        sys.exit(f"{a.data} holds no collection: run `python -m collector init` or `python -m collector demo`")
    if lock:
        a._lock = EngineLock(a.data)
    svc = GraphService(cfg)
    for w in svc.warnings:
        print("warning:", w)
    return svc


def catch_up(svc, quiet=False):
    """Apply the stream entries that the graph has not seen yet, with progress."""
    last = svc.stream.last()
    if svc.pos >= last:
        return 0
    t0 = time.time()
    todo, n, shown = last - svc.pos, 0, 0.0
    while True:
        k = svc.consume(max_entries=svc.cfg.batch_items * 4)
        n += k
        if not quiet and k and (time.time() - shown > 5 or n >= todo):
            shown = time.time()
            print(f"  {n:,} of {todo:,} entries; {svc.eng.N:,} items, day {svc.date_of_day(svc.eng.days_closed)}; "
                  f"{n / max(time.time() - t0, 1e-9):,.0f} entries/s", flush=True)
        if k == 0:
            break
    return n


def cmd_init(a):
    cfg = Config.load(a.data)
    if os.path.exists(cfg.path("collection.json")) and not a.force:
        sys.exit(f"{a.data} already holds a collection (use --force to overwrite its settings)")
    params = {}
    for p in a.param or []:
        k, v = p.split("=", 1)
        params[k] = json.loads(v)
    from kpgraph import DEFAULT
    bad = set(params) - set(DEFAULT)
    if bad:
        sys.exit(f"unknown parameters: {sorted(bad)}")
    cfg.params, cfg.seed = params, a.seed
    cfg.sources_file = os.path.abspath(a.sources) if a.sources else ""
    cfg.use_jieba = not a.no_jieba
    if a.snapshot_days:
        cfg.snapshot_days = a.snapshot_days
    cfg.save()
    print(f"collection initialized in {a.data}")


def cmd_replay(a):
    from .stream import Stream
    from .sources import replay
    cfg = Config.load(a.data)
    if not os.path.exists(cfg.path("collection.json")):
        sys.exit(f"{a.data} holds no collection: run `python -m collector init` first")
    st = Stream(cfg.stream_db)
    if st.last() and not a.force:
        sys.exit("the stream is not empty: a replay belongs in a new collection (or use --force)")
    if not st.last() and not os.path.exists(cfg.snapshot_file):
        cfg.seed = a.seed                      # label propagation seeded as in the experiments
        cfg.save()
    print(f"generating stream {a.seed} (scale {a.scale}" + (f", first {a.days} days" if a.days else "") + ")")
    n = replay.append(st, a.seed, a.scale, a.days)
    print(f"{n:,} items appended to the stream; `python -m collector run` builds the graph")


def cmd_collect(a):
    from .objects import Objects
    from .stream import Stream
    from .sources.connectors import collect
    cfg = Config.load(a.data)
    srcs = cfg.sources()
    if not srcs:
        sys.exit("no sources configured: init with --sources config/sources.example.json")
    n = collect(srcs, Stream(cfg.stream_db), Objects(cfg.objects_dir), keys=a.source or None)
    print(f"{n} new items in the stream")


def cmd_import(a):
    from .objects import Objects
    from .stream import Stream
    from .sources.connectors import FileImporter
    cfg = Config.load(a.data)
    src = dict(key=a.source, connector="files", path=a.folder)
    entry_type = a.type or cfg.sources().get(a.source, {}).get("type", "")
    imp = FileImporter(src, Stream(cfg.stream_db), Objects(cfg.objects_dir))
    imp.entry = lambda **f: dict(connector="files", source=a.source, type=entry_type, name=a.name or a.source,
                                 **{k: v for k, v in f.items() if v})
    print(f"{imp.collect()} files appended to the stream")


def cmd_run(a):
    svc = open_service(a)
    t0 = time.time()
    n = catch_up(svc)
    svc.snapshot()
    s = svc.stats()
    print(f"applied {n:,} entries in {time.time() - t0:.0f} s; {s['items']:,} items, {s['keyword_points']:,} keyword "
          f"points, {s['links']:,} links, {s['communities']} communities, {s['duplicates']:,} near-duplicates")


def cmd_serve(a):
    from .api import serve
    svc = open_service(a)
    catch_up(svc)
    threads = []
    if a.collect:
        from .scheduler import Scheduler
        threads.append(Scheduler(svc.sources_cfg, svc.stream, svc.objects, svc.cfg.tz_hours))
    serve(svc, a.host, a.port, a.verbose, threads, a.open)


def cmd_demo(a):
    from .stream import Stream
    if not os.path.exists(Config.load(a.data).path("collection.json")):
        a.param, a.force, a.no_jieba, a.sources = None, False, False, None
        cmd_init(a)
    st = Stream(Config.load(a.data).stream_db)
    n = st.last()
    st.close()
    if n == 0:                                  # a new collection, or a demo stopped before its replay
        a.force = False
        cmd_replay(a)
    else:
        print(f"{a.data} already holds a collection ({n:,} stream entries): serving it. "
              f"For another replay, use another --data folder or remove this one.")
    svc = open_service(a)
    t0 = time.time()
    catch_up(svc)
    svc.snapshot()
    print(f"graph ready in {time.time() - t0:.0f} s")
    from .api import serve
    serve(svc, a.host, a.port, a.verbose, open_browser=a.open)


def show(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def cmd_search(a):
    svc = open_service(a)
    catch_up(svc, quiet=True)
    r = svc.search(a.query, a.mode, a.limit)
    print(f"query terms: {r['terms']}; {r['total']} results")
    for k, c in enumerate(r["results"], 1):
        rep = f"  (+{len(c['reposts'])} reposts)" if c["reposts"] else ""
        print(f"{k:3}. [{c['id']}] {c['time']} {c['source']['name']}{rep}\n     {c['title'][:110]}\n"
              f"     keyword points: {', '.join(x['text'] for x in c['keywords'])}")


def cmd_item(a):
    svc = open_service(a)
    catch_up(svc, quiet=True)
    r = svc.item(a.id)
    if r is None:
        sys.exit(f"no item {a.id}")
    if r["body"] and len(r["body"]) > 600:
        r["body"] = r["body"][:600] + " ..."
    show(r)


def cmd_stats(a):
    svc = open_service(a)
    catch_up(svc, quiet=True)
    s = svc.stats()
    s["tables"] = svc.store.counts()
    show(s)


def cmd_topics(a):
    svc = open_service(a)
    catch_up(svc, quiet=True)
    t = svc.topics()
    for c in t["communities"]:
        flag = " HOT" if c["hot"] else ""
        first = f", first hot {c['first_hot']}" if c["first_hot"] else ""
        print(f"[{c['label']}] {c['items']:,} items, {c['size']} keyword points, {c['week']} in the last 7 days"
              f"{first}{flag}\n     {', '.join(c['keywords'])}")
    print(f"general partition: {t['general_items']} items; items in earlier partitions: {t['earlier_partition_items']}")


def cmd_sources(a):
    svc = open_service(a)
    catch_up(svc, quiet=True)
    for s in svc.sources():
        tt = ", ".join(f"{x['text']} ({x['coverage']:.2f})" for x in s["template_terms"][:4])
        print(f"[{s['id']}] {s['name']} ({s['type']}), {s['items']:,} items; template terms: {tt or '-'}")


def cmd_delete(a):
    svc = open_service(a)
    svc.stream.append("delete", {"items": a.ids})
    catch_up(svc, quiet=True)
    svc.snapshot()
    print(f"deleted {len(a.ids)} item(s)")


def cmd_retire(a):
    svc = open_service(a)
    catch_up(svc, quiet=True)
    ids = svc.retire_candidates(a.days)
    if ids:
        svc.stream.append("retire", {"items": ids})
        catch_up(svc, quiet=True)
        svc.snapshot()
    print(f"moved {len(ids)} items older than {a.days} days, whose links lead only to items as old, to cold storage")


def cmd_demo_site(a):
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    site = os.path.join(ROOT, "examples", "site")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=site)
    httpd = ThreadingHTTPServer((a.host, a.port), handler)
    print(f"sample website on http://{a.host}:{a.port}/ (Ctrl+C stops)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m collector", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder of the collection (default: data)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="create a collection")
    p.add_argument("--sources", help="source configuration (JSON)")
    p.add_argument("--param", action="append", help="engine parameter, e.g. --param P=200")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--snapshot-days", type=int, default=0)
    p.add_argument("--no-jieba", action="store_true", help="segment with the dictionary only")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("replay", help="append a generated stream (Section 7.1)")
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--days", type=int, help="only the first DAYS days")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("collect", help="run the connectors once")
    p.add_argument("--source", action="append", help="only this source (repeatable)")
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("import", help="import the files of a folder")
    p.add_argument("folder")
    p.add_argument("--source", required=True, help="source key")
    p.add_argument("--name", help="source name")
    p.add_argument("--type", help="source type (GOV, NEWS, ENT, ACAD, PAT, WECHAT)")
    p.set_defaults(fn=cmd_import)

    sub.add_parser("run", help="apply the stream to the graph").set_defaults(fn=cmd_run)

    for name, fn in (("serve", cmd_serve), ("demo", cmd_demo)):
        p = sub.add_parser(name, help="REST interface and console" if name == "serve" else
                           "replayed collection and console")
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--verbose", action="store_true", help="log every request")
        p.add_argument("--open", action="store_true", help="open the console in the web browser")
        if name == "serve":
            p.add_argument("--collect", action="store_true", help="run the connectors on their schedule")
        else:
            p.add_argument("--seed", type=int, default=104)
            p.add_argument("--scale", type=float, default=1.0)
            p.add_argument("--days", type=int, default=120, help="days of the stream to replay (546 = all)")
            p.add_argument("--snapshot-days", type=int, default=30)
        p.set_defaults(fn=fn)

    p = sub.add_parser("search", help="search the collection")
    p.add_argument("query")
    p.add_argument("--mode", default="fused", choices=("fused", "graph", "bm25"))
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("item", help="show an item")
    p.add_argument("id", type=int)
    p.set_defaults(fn=cmd_item)

    for name, fn in (("stats", cmd_stats), ("topics", cmd_topics), ("sources", cmd_sources)):
        sub.add_parser(name).set_defaults(fn=fn)

    p = sub.add_parser("delete", help="delete items")
    p.add_argument("ids", type=int, nargs="+")
    p.set_defaults(fn=cmd_delete)

    p = sub.add_parser("retire", help="move old items to cold storage")
    p.add_argument("--days", type=int, required=True, help="retention period")
    p.set_defaults(fn=cmd_retire)

    p = sub.add_parser("demo-site", help="serve the sample website")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_demo_site)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
