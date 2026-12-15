"""Connectors of the collection layer (Section 6.1 of the paper). Each one appends the items it finds
to the stream; the processing layer turns them into fields and words later.

web     a crawler adapter: reads list pages, follows the article links that match a pattern and keeps
        the raw page in the object store, to be cut by the source's extraction template;
rss     an RSS 2.0 or Atom feed;
json    a JSON interface such as a journal or patent service, with a mapping of its fields;
files   an importer for the .txt, .md, .html and .docx files of a folder.

A URL is collected once: the stream remembers the URLs it has seen.
"""
import json
import os
import re
from urllib.parse import urljoin
from xml.etree import ElementTree

from ..htmltext import parse, select
from ..processing import decode
from .fetch import Fetcher

NS = {"atom": "{http://www.w3.org/2005/Atom}", "content": "{http://purl.org/rss/1.0/modules/content/}"}


class Connector:
    def __init__(self, cfg, stream, objects, fetcher=None):
        self.cfg = cfg
        self.key = cfg["key"]
        self.stream = stream
        self.objects = objects
        self.fetcher = fetcher or Fetcher()
        self.delay = cfg.get("delay", 1.0)

    def get(self, url):
        return self.fetcher.get(url, delay=self.delay)

    def entry(self, **fields):
        d = dict(connector=self.cfg["connector"], source=self.key)
        d.update({k: v for k, v in fields.items() if v})
        return d

    def collect(self):
        raise NotImplementedError


class WebAdapter(Connector):
    """cfg: start (URL or list of list pages), link_pattern (regex for article URLs), max_pages."""

    def collect(self):
        starts = self.cfg["start"] if isinstance(self.cfg["start"], list) else [self.cfg["start"]]
        pat = re.compile(self.cfg.get("link_pattern", "."))
        links = []
        for s in starts:
            root = parse(decode(self.get(s)))
            for a in select(root, "a[href]"):
                url = urljoin(s, a.attrs["href"]).split("#")[0]
                if pat.search(url) and url not in links:
                    links.append(url)
        if self.cfg.get("oldest_first", True):     # list pages show the newest first
            links.reverse()
        new = [u for u in links if not self.stream.seen(u)]
        n = 0
        for url in new[: self.cfg.get("max_pages", 50)]:  # the rest follow in the next runs
            oid = self.objects.put(self.get(url))
            n += self.stream.append("item", self.entry(url=url, object=oid), url=url) is not None
        return n


def parse_feed(data):
    """Entries of an RSS 2.0 or Atom feed: title, url, body (HTML), tags, published."""
    root = ElementTree.fromstring(data)
    out = []
    if root.tag == NS["atom"] + "feed":
        for e in root.iter(NS["atom"] + "entry"):
            link = ""
            for ln in e.findall(NS["atom"] + "link"):
                if ln.get("rel", "alternate") == "alternate":
                    link = ln.get("href", "")
                    break
            body = e.findtext(NS["atom"] + "content") or e.findtext(NS["atom"] + "summary") or ""
            out.append(dict(title=e.findtext(NS["atom"] + "title") or "", url=link, body=body,
                            tags=[c.get("term", "") for c in e.findall(NS["atom"] + "category")],
                            published=e.findtext(NS["atom"] + "published") or e.findtext(NS["atom"] + "updated") or ""))
    else:
        for e in root.iter("item"):
            body = e.findtext(NS["content"] + "encoded") or e.findtext("description") or ""
            out.append(dict(title=e.findtext("title") or "", url=(e.findtext("link") or "").strip(), body=body,
                            tags=[c.text for c in e.findall("category") if c.text],
                            published=e.findtext("pubDate") or ""))
    return out


class FeedConnector(Connector):
    """cfg: url of the feed."""

    def collect(self):
        n = 0
        for e in reversed(parse_feed(self.get(self.cfg["url"]))):   # oldest first
            if not e["url"] or self.stream.seen(e["url"]):
                continue
            n += self.stream.append("item", self.entry(**e), url=e["url"]) is not None
        return n


def dig(obj, path):
    for k in [p for p in path.split(".") if p]:
        obj = obj[int(k)] if isinstance(obj, list) else obj.get(k, {})
    return obj


class JsonConnector(Connector):
    """cfg: url, items (dot path to the list of records), fields {title, body, tags, url, published}."""

    def collect(self):
        data = json.loads(decode(self.get(self.cfg["url"])))
        records = dig(data, self.cfg.get("items", ""))
        fmap = dict(title="title", body="body", tags="tags", url="url", published="published")
        fmap.update(self.cfg.get("fields", {}))
        n = 0
        for r in records:
            e = {f: (dig(r, p) if p else "") for f, p in fmap.items()}
            e = {k: (v if k == "tags" else str(v)) for k, v in e.items() if v not in ({}, None, "")}
            url = str(e.get("url") or f"{self.cfg['url']}#{e.get('title', '')}|{e.get('published', '')}")
            e["url"] = url
            if self.stream.seen(url):
                continue
            n += self.stream.append("item", self.entry(**e), url=url) is not None
        return n


class FileImporter(Connector):
    """cfg: path (folder), extensions; a changed file is imported again as a new item."""
    EXT = (".txt", ".md", ".html", ".htm", ".docx")

    def collect(self):
        folder = self.cfg["path"]
        ext = tuple(self.cfg.get("extensions", self.EXT))
        files = []
        for dirpath, _, names in os.walk(folder):
            for nm in names:
                if nm.lower().endswith(ext):
                    p = os.path.abspath(os.path.join(dirpath, nm))
                    files.append((os.stat(p).st_mtime, p))
        n = 0
        for _, p in sorted(files):
            st = os.stat(p)
            key = f"file://{p}?{st.st_mtime_ns}:{st.st_size}"
            if self.stream.seen(key):
                continue
            with open(p, "rb") as f:
                oid = self.objects.put(f.read())
            n += self.stream.append("item", self.entry(url=key, object=oid, name_hint=os.path.basename(p)),
                                    url=key) is not None
        return n


CONNECTORS = {"web": WebAdapter, "rss": FeedConnector, "json": JsonConnector, "files": FileImporter}


def collect(sources, stream, objects, keys=None, log=print, fetcher=None):
    """Run the connectors of the configured sources once; returns the number of new items. The sources
    share one fetcher, so that the delay between requests holds per host."""
    fetcher = fetcher or Fetcher()
    total = 0
    for key, cfg in sources.items():
        if keys and key not in keys:
            continue
        cls = CONNECTORS.get(cfg.get("connector"))
        if cls is None:
            continue
        try:
            n = cls(cfg, stream, objects, fetcher).collect()
            log(f"{key}: {n} new items")
            total += n
        except Exception as e:                       # one failing source does not stop the others
            log(f"{key}: {type(e).__name__}: {e}")
    return total
