"""Collection and processing layers: the connectors against the sample website of examples/site,
extraction templates, file import, segmentation, and the whole pipeline into the graph."""
import functools
import json
import os
import tempfile
import threading
import unittest
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from collector.objects import Objects
from collector.processing import apply_template, docx_text, split_tags
from collector.segment import Segmenter
from collector.service import GraphService
from collector.settings import ROOT, Config
from collector.sources import Fetcher, collect, parse_feed
from collector.stream import Stream
from kpgraph import TermDict

SITE = os.path.join(ROOT, "examples", "site")
INBOX = os.path.join(ROOT, "examples", "inbox")
USERDICT = os.path.join(ROOT, "config", "userdict.txt")
STOPWORDS = os.path.join(ROOT, "config", "stopwords.txt")


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve_folder(folder):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=folder))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def make_docx(path, paragraphs):
    """A minimal Word document with the given paragraphs."""
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/></Types>')
        z.writestr("word/document.xml", f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{ns}">'
                   f"<w:body>{body}</w:body></w:document>")


def site_sources(port, inbox):
    base = f"http://127.0.0.1:{port}"
    with open(os.path.join(ROOT, "config", "sources.example.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for s in cfg["sources"]:
        for k in ("start", "url"):
            if k in s:
                s[k] = s[k].replace("http://127.0.0.1:8765", base)
        s["delay"] = 0
        if s["connector"] == "files":
            s["path"] = inbox
    return cfg


class Templates(unittest.TestCase):
    def test_government_page(self):
        """The template cuts the fields; its remove rules drop the share bar and the navigation, while the
        print bar inside the body selector leaks into the body, as templates do (Section 3.2)."""
        with open(os.path.join(SITE, "gov", "a2.html"), encoding="utf-8") as f:
            html = f.read()
        tpl = {"title": "h1.article-title", "body": "div.article-content", "tags": "meta[name=keywords]@content",
               "published": "meta[name=publishdate]@content", "remove": ["div.share", "nav"]}
        f = apply_template(html, tpl)
        self.assertEqual(f["title"], "秦源高新区百兆瓦时储能电站项目并网运行")
        self.assertEqual(split_tags(f["tags"]), ["储能电站", "钠离子电池", "调峰"])
        self.assertEqual(f["published"], "2026-11-06")
        self.assertIn("钠离子电池", f["body"])
        self.assertIn("打印本页", f["body"])                    # leaked template text
        self.assertNotIn("分享到", f["body"])
        self.assertNotIn("机构概况", f["body"])
        generic = apply_template(html)                          # the default template finds the title too
        self.assertIn("储能电站", generic["title"])

    def test_feeds(self):
        with open(os.path.join(SITE, "news", "rss.xml"), "rb") as f:
            entries = parse_feed(f.read())
        self.assertEqual(len(entries), 5)
        self.assertTrue(entries[0]["url"].endswith("/news/n5.html"))
        self.assertEqual(entries[0]["tags"], ["医疗器械"])
        atom = (b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry><title>T</title>'
                b'<link rel="alternate" href="http://x/1"/><summary>S</summary><category term="c"/>'
                b"<updated>2026-01-01</updated></entry></feed>")
        self.assertEqual(parse_feed(atom), [dict(title="T", url="http://x/1", body="S", tags=["c"],
                                                 published="2026-01-01")])

    def test_omitted_end_tags(self):
        """Rows, cells, list items and paragraphs without end tags do not nest without limit."""
        from collector.htmltext import parse, text
        html = "<table>" + "".join(f"<tr><td>row {i}<td>cell {i}" for i in range(3000)) + "</table>"
        self.assertEqual(text(parse(html)).count("row "), 3000)
        self.assertEqual(text(parse("<ul><li>a<li>b</ul><p>one<p>two<div>three</div>")),
                         "a\nb\none\ntwo\nthree")

    def test_docx(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "a.docx")
            make_docx(p, ["标题", "第一段", "第二段"])
            with open(p, "rb") as f:
                self.assertEqual(docx_text(f.read()), ["标题", "第一段", "第二段"])


class Segmentation(unittest.TestCase):
    def test_dictionary_backend(self):
        s = Segmenter(USERDICT, STOPWORDS, use_jieba=False)
        self.assertEqual(s.backend, "dictionary")
        self.assertEqual(s.words("秦源高新区百兆瓦时储能电站并网，the eVTOL test"),
                         ["秦源高新区", "储能电站", "并网", "eVTOL", "test"])

    def test_jieba_backend(self):
        s = Segmenter(USERDICT, STOPWORDS)
        if s.backend != "jieba":
            self.skipTest("jieba is not installed")
        w = s.words("秦源高新区百兆瓦时储能电站项目并网运行，钠离子电池的热管理装置")
        for x in ("秦源高新区", "储能电站", "项目", "钠离子电池", "热管理"):
            self.assertIn(x, w)
        self.assertNotIn("百", w)                                   # single characters outside the dictionary
        self.assertNotIn("的", w)

    def test_queries(self):
        vocab = TermDict(["drone delivery", "drone", "Xiangan County", "low-altitude economy", "储能电站"])
        s = Segmenter(USERDICT, STOPWORDS, use_jieba=False)
        t = vocab.text
        self.assertEqual([t[i] for i in s.query_terms("Xiangan County drone delivery", vocab)],
                         ["Xiangan County", "drone delivery"])
        self.assertEqual([t[i] for i in s.query_terms("drone, low-altitude economy", vocab)],
                         ["drone", "low-altitude economy"])
        self.assertEqual([t[i] for i in s.query_terms("储能电站", vocab)], ["储能电站"])
        self.assertEqual(s.query_terms("nothing known", vocab), [])


class Connectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = serve_folder(SITE)
        cls.port = cls.httpd.server_port

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_collect_and_build(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            inbox = os.path.join(tmp, "inbox")
            os.makedirs(inbox)
            for name in os.listdir(INBOX):
                with open(os.path.join(INBOX, name), "rb") as f, open(os.path.join(inbox, name), "wb") as g:
                    g.write(f.read())
            make_docx(os.path.join(inbox, "notice.docx"), ["秦岚半导体有限公司关于扩产的公告", "公司将扩产碳化硅功率模块。"])
            src_file = os.path.join(tmp, "sources.json")
            with open(src_file, "w", encoding="utf-8") as f:
                json.dump(site_sources(self.port, inbox), f, ensure_ascii=False)
            cfg = Config(data=os.path.join(tmp, "data"), sources_file=src_file)
            cfg.save()
            svc = GraphService(cfg)
            log = []
            self.assertEqual(collect(svc.sources_cfg, svc.stream, svc.objects, log=log.append), 15)
            self.assertEqual(collect(svc.sources_cfg, svc.stream, svc.objects, log=log.append), 0)  # seen before
            svc.consume()
            eng = svc.eng
            self.assertEqual(eng.N, 15)
            self.assertEqual({s["type"] for s in eng.sources}, {"GOV", "NEWS", "PAT", "ENT"})
            items = {(eng.sources[int(eng.src[d])]["key"], svc.store.item(d)["title"]): d for d in range(eng.n_items)}
            gov = items["qinyuan-gov", "秦源高新区百兆瓦时储能电站项目并网运行"]
            reposts = [d for d in range(eng.n_items) if eng.dup[d] == gov]
            self.assertEqual(len(reposts), 1)                        # the newspaper's repost of the notice
            self.assertEqual(eng.sources[int(eng.src[reposts[0]])]["name"], "秦源日报")
            doc = items["inbox", "秦岚半导体有限公司关于扩产的公告"]
            self.assertIn("碳化硅", [x["text"] for x in svc.item(doc)["keywords"]])
            r = svc.search("无人机配送")
            self.assertGreaterEqual(r["total"], 3)
            svc.close()

    def test_max_pages_skips_seen_links(self):
        """With max_pages = 2, four notices arrive over two runs, oldest first, and a third run finds
        nothing new."""
        from collector.sources import WebAdapter
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            stream, objects = Stream(os.path.join(tmp, "s.db")), Objects(os.path.join(tmp, "o"))
            cfg = dict(site_sources(self.port, tmp)["sources"][0], max_pages=2)
            got = [WebAdapter(cfg, stream, objects).collect() for _ in range(3)]
            self.assertEqual(got, [2, 2, 0])
            urls = [e[3]["url"].rsplit("/", 1)[1] for e in stream.read(0)]
            self.assertEqual(urls, ["a1.html", "a2.html", "a3.html", "a4.html"])
            stream.close()

    def test_robots_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "private"))
            with open(os.path.join(tmp, "robots.txt"), "w") as f:
                f.write("User-agent: *\nDisallow: /private/\n")
            with open(os.path.join(tmp, "private", "a.html"), "w") as f:
                f.write("<p>x</p>")
            with open(os.path.join(tmp, "a.html"), "w") as f:
                f.write("<p>y</p>")
            agents = []

            class Recording(Quiet):
                def do_GET(self):
                    agents.append((self.path, self.headers.get("User-Agent")))
                    super().do_GET()
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Recording, directory=tmp))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                fe = Fetcher(delay=0)
                base = f"http://127.0.0.1:{httpd.server_port}"
                self.assertEqual(fe.get(base + "/a.html"), b"<p>y</p>")
                with self.assertRaises(PermissionError):
                    fe.get(base + "/private/a.html")
                self.assertIn(("/robots.txt", "kpgraph-collector/1.0"), agents)
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
