"""Processing layer (Section 6.1 of the paper): remove markup and advertisements, apply the extraction
template of the source, parse the title, body, tags and publication date, and segment the text.

A stream entry comes from one of the connectors:
- web:    a page fetched by a website adapter; the raw HTML is in the object store and the source's
          template (config/sources.json) says where the fields are;
- rss, json, api: the fields of a feed entry, a JSON record or an item posted to the REST interface;
- files:  an imported file (.txt, .md, .html, .docx) in the object store;
- replay: an item of a generated stream, already segmented (Section 7.1).
"""
import io
import re
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree

from .htmltext import extract, parse, select, strip_markup

_TAG_SPLIT = re.compile("[,;|\\s%s]+" % "".join(chr(c) for c in (0xFF0C, 0xFF1B, 0x3001)))
DEFAULT_TEMPLATE = {
    "title": "h1, title",
    "body": "article, main, #content, .content, .article, body",
    "tags": "meta[name=keywords]@content",
    "published": "meta[name=publishdate]@content, time@datetime, time",
    "remove": ["header", "nav", "footer", "aside", "form"],
}


@dataclass
class Item:
    source: str                     # source key
    name: str                       # source name
    stype: str                      # source type: GOV, NEWS, ENT, ACAD, PAT, WECHAT or empty
    url: str
    title: str
    tags: str
    body: str
    published: str = ""
    words: dict = field(default_factory=dict)      # field -> segmented words
    raw: str = None                                 # object id of the raw page or file
    labels: dict = None                             # labels of a replayed item, known by construction


def split_tags(value):
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [t for t in _TAG_SPLIT.split(value or "") if t]


def apply_template(html, template=None):
    """Fields of a page under an extraction template: {field: selector} plus "remove": [selectors] for
    the parts of the page that do not belong to the item (navigation, share bars, advertisements)."""
    tpl = dict(DEFAULT_TEMPLATE, **(template or {}))
    root = parse(html)
    for sel in tpl.get("remove", []):
        for n in select(root, sel):
            n.remove()
    out = {}
    for f in ("title", "body", "tags", "published"):
        sel = tpl.get(f)
        val = ""
        if sel:
            for alt in sel.split(","):                  # first alternative that gives text
                val = extract(root, alt.strip())
                if val:
                    break
        out[f] = val
    out["title"] = out["title"].split("\n")[0]
    return out


def docx_text(data):
    """Paragraphs of a Word document (.docx), without any library."""
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    paras = []
    for p in root.iter(ns + "p"):
        t = "".join(x.text or "" for x in p.iter(ns + "t")).strip()
        if t:
            paras.append(t)
    return paras


def decode(data):
    for enc in ("utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="replace")


class Processor:
    def __init__(self, sources, segmenter, objects):
        self.sources = sources            # source key -> configuration (name, type, template, ...)
        self.seg = segmenter
        self.objects = objects
        self.vocabs = {}                  # replay vocabularies: name -> list of words

    def add_vocab(self, name, words):
        self.vocabs[name] = list(words)

    def process(self, data):
        key = data["source"]
        cfg = self.sources.get(key, {})
        name = data.get("name") or cfg.get("name") or key
        stype = data.get("type") or cfg.get("type", "")
        conn = data.get("connector", "api")
        if conn == "replay":
            return self._replay(data, key, name, stype)
        raw = data.get("object")
        title = tags = body = published = ""
        if raw and conn in ("web", "files"):
            blob = self.objects.get(raw)
            fname = (data.get("name_hint") or data.get("url") or "").lower()
            if fname.endswith(".docx"):
                paras = docx_text(blob)
                title, body = (paras[0], "\n".join(paras[1:])) if paras else ("", "")
            elif fname.endswith((".txt", ".md")):
                lines = [ln.strip() for ln in decode(blob).splitlines() if ln.strip()]
                title, body = (lines[0].lstrip("# "), "\n".join(lines[1:])) if lines else ("", "")
            else:
                f = apply_template(decode(blob), cfg.get("template"))
                title, body, tags, published = f["title"], f["body"], f["tags"], f["published"]
        else:
            title = strip_markup(data.get("title", ""))
            body = strip_markup(data.get("body", ""))
            tags = data.get("tags", "")
            published = data.get("published", "")
        tag_list = split_tags(tags)
        words = {"title": self.seg.words(title), "tags": [w for t in tag_list for w in self.seg.words(t)],
                 "body": self.seg.words(body)}
        return Item(key, name, stype, data.get("url", ""), title, ", ".join(tag_list), body, published or "",
                    words, raw)

    def _replay(self, data, key, name, stype):
        vocab = self.vocabs[data["vocab"]]
        f = data["fields"]
        words = {k: [vocab[i] for i in f.get(k, [])] for k in ("title", "tags", "body")}
        return Item(key, name, stype, data.get("url", ""), " · ".join(words["title"]), ", ".join(words["tags"]),
                    " · ".join(words["body"]), data.get("published", ""), words, None, data.get("labels"))
