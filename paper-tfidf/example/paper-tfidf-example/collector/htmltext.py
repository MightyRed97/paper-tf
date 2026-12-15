"""A small HTML tree with simple selectors, used by the extraction templates of the web adapters.

Selectors support tag names, #id, .class, [attr] and [attr=value] in compound form (div.content,
meta[name=keywords]), descendant combinators separated by spaces, alternatives separated by commas,
and a final @attr to take an attribute value instead of the text (meta[name=keywords]@content).
"""
import re
from html import unescape
from html.parser import HTMLParser

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
        "track", "wbr"}
SKIP = {"script", "style", "noscript", "template", "svg", "iframe"}
BLOCK = {"address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption", "figure",
         "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p",
         "pre", "section", "table", "td", "th", "tr", "ul", "title"}
# Elements whose end tag may be omitted: a new element of the key closes an open element of the first set,
# looking no further up than an element of the second set (a simplified HTML5 rule).
IMPLIED = {
    "li": ({"li"}, {"ul", "ol", "menu"}),
    "dt": ({"dt", "dd"}, {"dl"}),
    "dd": ({"dt", "dd"}, {"dl"}),
    "tr": ({"tr", "td", "th"}, {"table", "thead", "tbody", "tfoot"}),
    "td": ({"td", "th"}, {"tr", "table"}),
    "th": ({"td", "th"}, {"tr", "table"}),
    "thead": ({"thead", "tbody", "tfoot", "tr", "td", "th"}, {"table"}),
    "tbody": ({"thead", "tbody", "tfoot", "tr", "td", "th"}, {"table"}),
    "tfoot": ({"thead", "tbody", "tfoot", "tr", "td", "th"}, {"table"}),
    "option": ({"option"}, {"select", "datalist", "optgroup"}),
}
P_CLOSERS = {"address", "article", "aside", "blockquote", "details", "div", "dl", "fieldset", "figcaption",
             "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "main", "nav",
             "ol", "p", "pre", "section", "table", "ul"}


class Node:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag, attrs=None, parent=None):
        self.tag = tag
        self.attrs = attrs or {}
        self.children = []
        self.parent = parent

    def iter(self):
        """This node and all element nodes below it, in document order."""
        stack = [self]
        while stack:
            n = stack.pop()
            yield n
            stack.extend(c for c in reversed(n.children) if isinstance(c, Node))

    def classes(self):
        return self.attrs.get("class", "").split()

    def remove(self):
        if self.parent is not None:
            self.parent.children = [c for c in self.parent.children if c is not self]
            self.parent = None


class _Builder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root")
        self.cur = self.root

    def _close_implied(self, tag):
        rule = IMPLIED.get(tag)
        if rule:
            closes, bounds = rule
            n = self.cur
            while n.parent is not None and n.tag not in bounds:
                if n.tag in closes:
                    self.cur = n.parent
                    break
                n = n.parent
        if tag in P_CLOSERS:                            # a block element closes an open paragraph
            n = self.cur
            while n.parent is not None and (n.tag == "p" or n.tag not in BLOCK):
                if n.tag == "p":
                    self.cur = n.parent
                    break
                n = n.parent

    def handle_starttag(self, tag, attrs):
        self._close_implied(tag)
        node = Node(tag, {k: (v or "") for k, v in attrs}, self.cur)
        self.cur.children.append(node)
        if tag not in VOID:
            self.cur = node

    def handle_startendtag(self, tag, attrs):
        self.cur.children.append(Node(tag, {k: (v or "") for k, v in attrs}, self.cur))

    def handle_endtag(self, tag):
        n = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:     # close up to the matching element
            self.cur = n.parent

    def handle_data(self, data):
        if data:
            self.cur.children.append(data)


def parse(html):
    b = _Builder()
    b.feed(html)
    b.close()
    return b.root


_COMPOUND = re.compile(r"([a-zA-Z][\w-]*|\*)?((?:[#.][\w-]+|\[[^\]]+\])*)")
_PART = re.compile(r"[#.][\w-]+|\[[^\]]+\]")


def _compile(compound):
    m = _COMPOUND.fullmatch(compound)
    if not m:
        raise ValueError(f"unsupported selector: {compound!r}")
    tag = m.group(1)
    tests = []
    for p in _PART.findall(m.group(2) or ""):
        if p[0] == "#":
            tests.append(("id", p[1:]))
        elif p[0] == ".":
            tests.append(("class", p[1:]))
        else:
            body = p[1:-1]
            if "=" in body:
                k, v = body.split("=", 1)
                tests.append(("attr=", (k.strip(), v.strip().strip("'\""))))
            else:
                tests.append(("attr", body.strip()))
    return tag, tests


def _matches(node, tag, tests):
    if tag and tag != "*" and node.tag != tag:
        return False
    for kind, v in tests:
        if kind == "id" and node.attrs.get("id") != v:
            return False
        if kind == "class" and v not in node.classes():
            return False
        if kind == "attr" and v not in node.attrs:
            return False
        if kind == "attr=" and node.attrs.get(v[0]) != v[1]:
            return False
    return True


def select(root, selector):
    """Nodes matching the selector (without a trailing @attr), in document order."""
    out, seen = [], set()
    for alt in selector.split(","):
        steps = [_compile(s) for s in alt.split()]
        if not steps:
            continue
        cur = [root]
        for tag, tests in steps:
            nxt, ids = [], set()
            for base in cur:
                for n in base.iter():
                    if n is not base and id(n) not in ids and _matches(n, tag, tests):
                        ids.add(id(n))
                        nxt.append(n)
            cur = nxt
        for n in cur:
            if id(n) not in seen:
                seen.add(id(n))
                out.append(n)
    return out


def text(node):
    """Visible text of a node, with line breaks at block elements and normalized spaces."""
    parts = []
    stack = list(reversed(node.children))               # iterative: deep pages cannot exhaust the stack
    while stack:
        c = stack.pop()
        if isinstance(c, str):
            parts.append(c)
        elif c.tag not in SKIP:
            if c.tag in BLOCK:
                parts.append("\n")
                stack.append("\n")                      # the line break after the element
            stack.extend(reversed(c.children))
    lines = (re.sub(r"[ \t\r\f\v\u00a0\u3000]+", " ", ln).strip() for ln in "".join(parts).split("\n"))
    return "\n".join(ln for ln in lines if ln)


def extract(root, selector):
    """Text (or attribute value, with @attr) of all nodes matching the selector, one per line."""
    attr = None
    if "@" in selector:
        selector, attr = selector.rsplit("@", 1)
    vals = []
    for n in select(root, selector):
        vals.append(n.attrs.get(attr, "").strip() if attr else text(n))
    return "\n".join(v for v in vals if v)


def strip_markup(html):
    """Plain text of an HTML fragment, such as the description of a feed entry."""
    if "<" not in html:
        return unescape(html).strip()
    return text(parse(html))
