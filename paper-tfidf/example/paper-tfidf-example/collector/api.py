"""Service layer (Section 6.1 of the paper): the REST interface and the web console.

The paper's system uses FastAPI; this example uses the standard library's HTTP server with the same
resources, so that nothing has to be installed:

    GET    /api/stats                         size of the collection, stream position, snapshot
    GET    /api/search?q=&mode=fused|graph|bm25&limit=&offset=
    GET    /api/suggest?q=                    known terms for a prefix
    GET    /api/items/<id>                    an item with its keyword points, links and reposts
    GET    /api/items/<id>/graph              the item as a small graph for the console
    POST   /api/items                         collect an item: {"source", "title", "body", ...}
    DELETE /api/items/<id>                    delete an item
    GET    /api/topics                        keyword communities and the hot rule
    GET    /api/topics/<label>?limit=&offset= the items of one community
    GET    /api/sources                       sources with the template terms the source factor found
    GET    /api/maintenance                   the work of the refresh per day
    POST   /api/maintenance/audit             agreement of the keyword sets with a recomputation

Writes go through the stream: the graph engine stays the only writer of the graph.

Requests must name this server in their Host header (against DNS rebinding), and writes from a browser
must come from the console's own origin with a JSON body, so that other web pages cannot post to it.
"""
import json
import mimetypes
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_BODY = 2 * 1024 * 1024
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def make_handler(service, verbose=False, hosts=()):
    allowed = LOCAL_HOSTS | {h.lower() for h in hosts}
    any_host = bool(allowed & {"0.0.0.0", "::", ""})        # bound to every interface: no Host check

    class Handler(BaseHTTPRequestHandler):
        server_version = "kpgraph-collector/1.0"

        def _host_ok(self):
            if any_host:
                return True
            h = (self.headers.get("Host") or "").strip().lower()
            name = h[1:h.find("]")] if h.startswith("[") and "]" in h else h.rsplit(":", 1)[0]
            return name in allowed

        def _guard(self, write):
            """Refuse requests for another host name, and writes from other web pages."""
            if not self._host_ok():
                self._error(403, "unknown Host")
                return False
            if write:
                origin = self.headers.get("Origin")
                if origin is not None and urlparse(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
                    self._error(403, "cross-site request refused")
                    return False
                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if self.command == "POST" and ctype != "application/json":
                    self._error(415, "send JSON with Content-Type: application/json")
                    return False
            return True

        def log_message(self, fmt, *args):
            if verbose:
                super().log_message(fmt, *args)

        # -------------------------------------------------------------- helpers
        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code, msg):
            self._send(code, {"error": msg})

        def _query(self):
            u = urlparse(self.path)
            return u.path, {k: v[-1] for k, v in parse_qs(u.query).items()}

        def _int(self, q, key, default, lo=0, hi=1000):
            try:
                return max(lo, min(hi, int(q.get(key, default))))
            except ValueError:
                return default

        def _static(self, path):
            name = "index.html" if path in ("/", "/index.html") else path[len("/static/"):]
            full = os.path.normpath(os.path.join(WEB, name))
            if not full.startswith(WEB + os.sep) or not os.path.isfile(full):
                return self._error(404, "not found")
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            with open(full, "rb") as f:
                self._send(200, f.read(), ctype)

        # -------------------------------------------------------------- GET
        def do_GET(self):
            if not self._guard(False):
                return
            path, q = self._query()
            try:
                if path == "/" or path.startswith("/static/") or path == "/index.html":
                    return self._static(path)
                if path == "/api/stats":
                    return self._send(200, service.stats())
                if path == "/api/search":
                    mode = q.get("mode", "fused")
                    if mode not in ("fused", "graph", "bm25"):
                        return self._error(400, "mode must be fused, graph or bm25")
                    return self._send(200, service.search(q.get("q", ""), mode, self._int(q, "limit", 20, 1, 100),
                                                          self._int(q, "offset", 0, 0, 10 ** 6)))
                if path == "/api/suggest":
                    return self._send(200, service.suggest(q.get("q", "")))
                m = re.fullmatch(r"/api/items/(\d+)(/graph)?", path)
                if m:
                    d = int(m.group(1))
                    r = service.item_graph(d) if m.group(2) else service.item(d)
                    return self._send(200, r) if r is not None else self._error(404, f"no item {d}")
                if path == "/api/topics":
                    return self._send(200, service.topics())
                m = re.fullmatch(r"/api/topics/(-?\d+)", path)
                if m:
                    r = service.topic(int(m.group(1)), self._int(q, "limit", 30, 1, 200),
                                      self._int(q, "offset", 0, 0, 10 ** 6))
                    return self._send(200, r) if r is not None else self._error(404, "no such community")
                if path == "/api/sources":
                    return self._send(200, service.sources())
                if path == "/api/maintenance":
                    return self._send(200, service.maintenance(self._int(q, "days", 60, 1, 1000)))
                return self._error(404, "not found")
            except Exception as e:                  # report, keep serving
                return self._error(500, f"{type(e).__name__}: {e}")

        # -------------------------------------------------------------- POST / DELETE
        def _json_body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_POST(self):
            if not self._guard(True):
                return
            path, _ = self._query()
            try:
                if path == "/api/items":
                    d = self._json_body()
                    if not isinstance(d, dict) or not d.get("source") or not (d.get("title") or d.get("body")):
                        return self._error(400, "need source and title or body")
                    entry = dict(connector="api", source=str(d["source"])[:200])
                    for k in ("name", "type", "title", "body", "url", "published"):
                        if d.get(k):
                            entry[k] = str(d[k])
                    if d.get("tags"):
                        entry["tags"] = d["tags"] if isinstance(d["tags"], list) else str(d["tags"])
                    pos = service.stream.append("item", entry, url=entry.get("url"))
                    if pos is None:
                        return self._send(200, {"accepted": False, "reason": "URL already collected"})
                    return self._send(202, {"accepted": True, "stream_pos": pos})
                if path == "/api/maintenance/audit":
                    return self._send(200, service.audit())
                return self._error(404, "not found")
            except (ValueError, json.JSONDecodeError) as e:
                return self._error(400, str(e))
            except Exception as e:
                return self._error(500, f"{type(e).__name__}: {e}")

        def do_DELETE(self):
            if not self._guard(True):
                return
            path, _ = self._query()
            m = re.fullmatch(r"/api/items/(\d+)", path)
            if not m:
                return self._error(404, "not found")
            pos = service.stream.append("delete", {"items": [int(m.group(1))]})
            return self._send(202, {"accepted": True, "stream_pos": pos})

    return Handler


class EngineLoop(threading.Thread):
    """Consumes the stream in the background while the server runs."""

    def __init__(self, service, idle=0.5):
        super().__init__(daemon=True)
        self.service, self.idle = service, idle
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                n = self.service.consume(max_entries=self.service.cfg.batch_items)
            except Exception as e:
                # keep the loop alive: the entries of the batch are applied in memory, and their
                # database write is retried with the next batch
                print(f"engine: {type(e).__name__}: {e}", flush=True)
                n = 0
            if n == 0:
                self.stop.wait(self.idle)


def serve(service, host="127.0.0.1", port=8000, verbose=False, threads=(), open_browser=False):
    httpd = ThreadingHTTPServer((host, port), make_handler(service, verbose, hosts=(host,)))
    loop = EngineLoop(service)
    loop.start()
    for t in threads:
        t.start()
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::', '') else host}:{httpd.server_port}/"
    print(f"console: {url}   (Ctrl+C stops)", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=[url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        loop.stop.set()
        for t in threads:
            getattr(t, "stop", threading.Event()).set()
        loop.join(timeout=30)
        service.snapshot()
        print("stopped; snapshot written", flush=True)
    return httpd
