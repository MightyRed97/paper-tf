"use strict";
// Console of the data collection system: search, item view with its keyword points and links as a
// graph that the analyst can expand, topic view, sources and maintenance. Text from the collection is
// always inserted as text, never as HTML.

const $ = (s) => document.querySelector(s);
const fmt = (n) => Number(n).toLocaleString("en-US");

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const k of kids.flat()) {
    if (k === null || k === undefined || k === false) continue;
    e.append(k instanceof Node ? k : String(k));
  }
  return e;
}

function short(s, n) { s = String(s || ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; }

// ------------------------------------------------------------------ tabs and summary
const loaded = {};
function showTab(name) {
  if (name !== "search" || !location.hash.startsWith("#search/")) history.replaceState(null, "", "#" + name);
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("hidden", t.id !== "tab-" + name));
  if (name === "topics") loadTopics();
  if (name === "sources" && !loaded.sources) loadSources();
  if (name === "maintenance") loadMaintenance();
}
document.querySelectorAll("#tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));

async function loadSummary() {
  try {
    const s = await api("/api/stats");
    const box = $("#summary");
    box.replaceChildren(
      el("b", {}, fmt(s.items)), " items · ", el("b", {}, fmt(s.keyword_points)), " keyword points · ",
      el("b", {}, fmt(s.links)), " links · ", el("b", {}, s.communities), " communities · ",
      el("b", {}, fmt(s.duplicates)), " near-duplicates · last day ", el("b", {}, s.last_day || "–"),
      s.stream_last > s.stream_pos ? ` · ${fmt(s.stream_last - s.stream_pos)} stream entries waiting` : "",
      ` · segmenter: ${s.segmenter}`);
    if (s.warnings && s.warnings.length) box.append(el("div", { class: "danger" }, s.warnings.join(" ")));
  } catch (e) { $("#summary").textContent = "service unavailable: " + e.message; }
}
loadSummary();
setInterval(loadSummary, 10000);

// ------------------------------------------------------------------ search
const search = { q: "", mode: "fused", offset: 0 };
$("#search-form").addEventListener("submit", (ev) => { ev.preventDefault(); runSearch(false); });

async function runSearch(more) {
  if (!more) {
    search.q = $("#q").value.trim();
    search.mode = $("#mode").value;
    search.offset = 0;
    $("#results").replaceChildren();
  }
  if (!search.q) return;
  history.replaceState(null, "", "#search/" + encodeURIComponent(search.q));
  const r = await api(`/api/search?q=${encodeURIComponent(search.q)}&mode=${search.mode}&limit=20&offset=${search.offset}`);
  $("#search-info").textContent = r.terms.length
    ? `Query terms: ${r.terms.join(", ")} — ${fmt(r.total)} items (near-duplicates shown under their original)`
    : "None of the query words is a known term. Try a suggestion from the list.";
  for (const c of r.results) $("#results").append(card(c));
  search.offset += r.results.length;
  const more_ = $("#search-more");
  more_.replaceChildren();
  if (search.offset < r.total) more_.append(el("button", { onclick: () => runSearch(true) }, "More results"));
}

function searchFor(text) {
  showTab("search");
  $("#q").value = text;
  runSearch(false);
}

let suggestTimer = null;
$("#q").addEventListener("input", () => {
  clearTimeout(suggestTimer);
  suggestTimer = setTimeout(async () => {
    const v = $("#q").value.trim();
    if (v.length < 2) return;
    const words = v.split(/\s+/);
    const list = await api(`/api/suggest?q=${encodeURIComponent(v)}`);
    $("#suggestions").replaceChildren(...list.map(s => el("option", { value: s.text }, `${fmt(s.df)} items`)));
    if (!list.length && words.length > 1) {
      const last = await api(`/api/suggest?q=${encodeURIComponent(words[words.length - 1])}`);
      const head = words.slice(0, -1).join(" ");
      $("#suggestions").replaceChildren(...last.map(s => el("option", { value: head + " " + s.text })));
    }
  }, 200);
});

function card(c) {
  const li = el("li", { class: "card", "data-id": c.id, onclick: () => openItem(c.id) },
    el("div", { class: "t" }, short(c.title, 160)),
    el("div", { class: "m" }, `${c.time} · ${c.source.name}`,
      c.reposts.length ? ` · also carried by ${c.reposts.length} other source${c.reposts.length > 1 ? "s" : ""}` : ""),
    el("div", { class: "chips" }, c.keywords.map(k => el("span", { class: "chip plain" }, k.text))));
  return li;
}

// ------------------------------------------------------------------ item view
async function openItem(id, expand) {
  document.querySelectorAll(".card").forEach(c => c.classList.toggle("selected", Number(c.dataset.id) === id));
  let it;
  try { it = await api(`/api/items/${id}`); } catch (e) { alert(e.message); return; }
  history.replaceState(null, "", `#item/${id}`);
  $("#placeholder").classList.add("hidden");
  const box = $("#item");
  box.classList.remove("hidden");
  const kmax = Math.max(...it.keywords.map(k => k.weight), 1e-9);
  const url = /^https?:\/\//.test(it.url) ? el("a", { href: it.url, target: "_blank", rel: "noopener noreferrer" }, short(it.url, 80))
    : (it.url ? short(it.url, 80) : null);
  const parts = [
    el("h2", {}, it.title || `item ${it.id}`),
    el("div", { class: "meta" }, `#${it.id} · ${it.time} · ${it.source.name}`, it.source.type ? ` (${it.source.type})` : "",
      url ? " · " : "", url),
  ];
  if (it.original) {
    parts.push(el("p", { class: "meta" }, "Near-duplicate of ",
      el("a", { href: "#", onclick: (e) => { e.preventDefault(); openItem(it.original.id); } }, `#${it.original.id}`),
      ` (${it.original.source.name}); its body is stored as a reference to the original plus the words it adds.`));
  }
  if (it.reposts.length) {
    parts.push(el("p", { class: "meta" }, "Also carried by: ", ...it.reposts.flatMap((r, i) => [i ? ", " : "",
      el("a", { href: "#", onclick: (e) => { e.preventDefault(); openItem(r.id); } }, r.source), ` (${r.time})`])));
  }
  parts.push(el("h3", {}, "Keyword points, Eq. (6)"),
    el("div", { class: "kw" }, it.keywords.flatMap(k => [
      el("span", { class: "chip", title: "Search for this keyword point", onclick: () => searchFor(k.text) }, k.text),
      el("div", { class: "bar", style: `width:${Math.max(2, 100 * k.weight / kmax)}%` }),
      el("span", { class: "muted" }, k.weight.toFixed(3))])));
  parts.push(el("h3", {}, "Graph"),
    el("div", { id: "graph-box" }),
    el("div", { class: "legend" }, el("span", { class: "lf" }, "selected item"), el("span", { class: "li" }, "data item"),
      el("span", { class: "lk" }, "keyword point"),
      el("span", {}, "Click an item to open it and add its links; click a keyword point to search for it.")));
  parts.push(el("h3", {}, `Links (${it.links.length}), strongest first`),
    it.links.length ? el("table", {},
      el("tr", {}, el("th", { class: "n" }, "r"), el("th", {}, "Item"), el("th", {}, "Source"), el("th", {}, "Shared keyword points")),
      it.links.map(l => el("tr", { class: "click", onclick: () => openItem(l.id, true) },
        el("td", { class: "n" }, l.r.toFixed(3)), el("td", {}, short(l.title, 70), l.duplicate ? " (near-duplicate)" : ""),
        el("td", {}, l.source), el("td", {}, l.shared.join(", ")))))
      : el("p", { class: "muted" }, "No links."));
  const st = it.storage;
  const facts = [["Partition", st.partition < 0 ? "general" : `community ${st.partition}`],
    ["Slot, block", `${st.slot}, block ${st.block} of 32 items`],
    ["Blocks read for the item and its 10 strongest links",
      `${st.blocks_community} with placement by community, ${st.blocks_arrival} in arrival order (${st.request_items} items)`],
    ["Boundary scores of Eq. (11)", `s_K = ${it.scores.s_K}, s_K+1 = ${it.scores.s_K1}`]];
  if (it.tags) facts.push(["Tags", it.tags]);
  if (it.labels) {
    const L = it.labels;
    facts.push(["Replay labels", `${L.topic}; subtopic ${L.subtopic} (${L.subtopic_terms.join(", ")})`
      + (L.event !== null ? `; event ${L.event}: ${L.event_names.join(", ")}` : "; no event")
      + (L.repost_of !== null ? `; repost of generator item ${L.repost_of}` : "")
      + (L.template_leaked ? "; template text leaked into the body" : "")]);
  }
  parts.push(el("h3", {}, "Storage and maintenance"), el("dl", { class: "facts" }, facts.flatMap(([a, b]) => [el("dt", {}, a), el("dd", {}, b)])));
  parts.push(el("h3", {}, it.original ? "Body of the original" : "Body"), el("div", { class: "body" }, it.body || "(empty)"));
  if (it.added && it.added.length) parts.push(el("p", { class: "meta" }, "Words this duplicate adds: " + it.added.join(", ")));
  parts.push(el("p", {}, el("button", { class: "danger", onclick: () => deleteItem(it.id) }, "Delete this item")));
  box.replaceChildren(...parts);
  await loadGraph(id, !!expand);
}

async function deleteItem(id) {
  if (!confirm(`Delete item ${id}? Its postings, co-occurrence counts and links are removed.`)) return;
  await api(`/api/items/${id}`, { method: "DELETE" });
  $("#item").replaceChildren(el("p", { class: "muted" }, `Item ${id} was sent for deletion; the graph engine applies it in a moment.`));
  setTimeout(loadSummary, 1500);
}

// ------------------------------------------------------------------ graph
const G = { nodes: new Map(), edges: new Map(), center: null, origin: null };
const SVGNS = "http://www.w3.org/2000/svg";
function sv(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}

async function loadGraph(id, merge) {
  const g = await api(`/api/items/${id}/graph`);
  const reset = !merge || !G.nodes.has(g.center) || G.nodes.size + g.nodes.length > 120;
  if (reset) { G.nodes.clear(); G.edges.clear(); G.origin = g.center; }
  const fresh = new Set();
  for (const n of g.nodes) {
    if (!G.nodes.has(n.id)) { G.nodes.set(n.id, Object.assign({}, n, { x: 0, y: 0 })); fresh.add(n.id); }
  }
  for (const e of g.edges) G.edges.set(e.source + ">" + e.target, e);
  G.center = g.center;
  place(g, fresh, reset);
  separate(150);
  draw();
}

// Ring layout: the keyword points of an item on an inner ring and its links on an outer ring, each link
// at the angle of the keyword points it shares; an expanded item puts its new nodes on the outward side.
function place(g, fresh, full) {
  const c = G.nodes.get(g.center);
  const o = G.nodes.get(G.origin) || c;
  const a0 = full ? -Math.PI / 2 : Math.atan2(c.y - o.y, c.x - o.x);
  const span = full ? 2 * Math.PI : 1.2 * Math.PI;
  const R1 = full ? 150 : 120, R2 = full ? 285 : 230;
  const kw = g.edges.filter(e => e.source === g.center && e.kind === "keyword" && fresh.has(e.target))
    .sort((p, q) => q.weight - p.weight);
  kw.forEach((e, i) => {
    const n = G.nodes.get(e.target);
    const a = full ? a0 + span * i / kw.length : a0 - span / 2 + span * (i + 0.5) / kw.length;
    n.x = c.x + R1 * Math.cos(a); n.y = c.y + R1 * Math.sin(a);
  });
  const ang = g.edges.filter(e => e.source === g.center && e.kind === "link" && fresh.has(e.target)).map(e => {
    let sx = 0, sy = 0;
    for (const f of g.edges) {
      if (f.source === e.target && f.kind === "keyword") {
        const k = G.nodes.get(f.target);
        sx += f.weight * (k.x - c.x); sy += f.weight * (k.y - c.y);
      }
    }
    return { e, a: Math.hypot(sx, sy) > 1 ? Math.atan2(sy, sx) : a0 };
  }).sort((p, q) => p.a - q.a);
  const gap = Math.min(span / Math.max(ang.length, 1), 0.45);
  for (let i = 1; i < ang.length; i++) if (ang[i].a - ang[i - 1].a < gap) ang[i].a = ang[i - 1].a + gap;
  ang.forEach(({ e, a }, i) => {
    const n = G.nodes.get(e.target);
    const r = R2 + (i % 2) * 45;
    n.x = c.x + r * Math.cos(a); n.y = c.y + r * Math.sin(a);
  });
}

function boxOf(n) {
  if (n.kind === "keyword") {
    const w = Math.min(200, 7 * short(n.label, 26).length + 16);
    return [n.x, n.y, w / 2, 11];
  }
  const w = 18 + 6.6 * short(n.label, 26).length;
  return [n.x + w / 2 - 9, n.y, w / 2, 10];
}

// Push apart nodes whose labels overlap; the item the graph started from stays in place.
function separate(iters) {
  const nodes = [...G.nodes.values()];
  const fixed = G.nodes.get(G.origin);
  for (let it = 0; it < iters; it++) {
    let moved = false;
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i], b = nodes[j];
        const [ax, ay, aw, ah] = boxOf(a), [bx, by, bw, bh] = boxOf(b);
        const ox = aw + bw + 6 - Math.abs(ax - bx), oy = ah + bh + 6 - Math.abs(ay - by);
        if (ox <= 0 || oy <= 0) continue;
        moved = true;
        let dx = 0, dy = 0;
        if (oy < ox) dy = (ay < by || (ay === by && i % 2) ? -1 : 1) * oy / 2;
        else dx = (ax < bx || (ax === bx && i % 2) ? -1 : 1) * ox / 2;
        if (a === fixed) { b.x -= 2 * dx; b.y -= 2 * dy; }
        else if (b === fixed) { a.x += 2 * dx; a.y += 2 * dy; }
        else { a.x += dx; a.y += dy; b.x -= dx; b.y -= dy; }
      }
    }
    if (!moved) break;
  }
}

function draw() {
  const box = $("#graph-box");
  if (!box) return;
  const nodes = [...G.nodes.values()];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const n of nodes) {
    const [cx, cy, hw, hh] = boxOf(n);
    x0 = Math.min(x0, cx - hw); x1 = Math.max(x1, cx + hw); y0 = Math.min(y0, cy - hh); y1 = Math.max(y1, cy + hh);
  }
  const pad = 16;
  const svg = sv("svg", { class: "graph", viewBox: `${x0 - pad} ${y0 - pad} ${x1 - x0 + 2 * pad} ${y1 - y0 + 2 * pad}`,
    role: "img", "aria-label": "Graph of the selected item, its keyword points and its links" });
  const focusEdges = new Set();
  for (const e of G.edges.values()) if (e.source === G.center) focusEdges.add(e.target);
  for (const e of G.edges.values()) {
    const a = G.nodes.get(e.source), b = G.nodes.get(e.target);
    if (!a || !b) continue;
    const link = e.kind === "link";
    const own = e.source === G.center;
    svg.append(sv("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: link ? "#257de0" : "#c2c2c2",
      "stroke-width": link ? 1 + 3 * e.weight : (own ? 1.4 : 1), "stroke-opacity": link ? 0.6 : (own ? 0.95 : 0.35) },
      sv("title", {}, link ? `link, r = ${e.weight}` : `w = ${e.weight}`)));
  }
  for (const n of nodes) {
    if (n.kind === "keyword") {
      const w = Math.min(200, 7 * short(n.label, 26).length + 16);
      svg.append(sv("g", { class: "node", transform: `translate(${n.x},${n.y})`, onclick: () => searchFor(n.label) },
        sv("rect", { x: -w / 2, y: -10, width: w, height: 20, rx: 10, fill: "#fdeee6", stroke: "#f47230", "stroke-width": 1.5 }),
        sv("text", { "text-anchor": "middle", y: 4 }, short(n.label, 26)),
        sv("title", {}, `keyword point: ${n.label}` + (n.community >= 0 ? ` (community ${n.community})` : ""))));
    } else {
      const focus = n.id === G.center;
      svg.append(sv("g", { class: "node", transform: `translate(${n.x},${n.y})`, onclick: () => openItem(n.item, true) },
        focus ? sv("circle", { r: 13, fill: "none", stroke: "#191919", "stroke-width": 2 }) : "",
        sv("circle", { r: focus ? 9 : 7, fill: "#257de0", stroke: "#ffffff", "stroke-width": 2 }),
        sv("text", { x: focus ? 17 : 12, y: 4, "font-weight": focus ? 600 : 400 }, short(n.label, 26)),
        sv("title", {}, `#${n.item} ${n.label} (${n.source})`)));
    }
  }
  box.replaceChildren(svg);
}

// ------------------------------------------------------------------ topics
async function loadTopics() {
  const t = await api("/api/topics");
  const rows = t.communities.map(c => el("tr", { class: "click", onclick: () => showTopic(c.label) },
    el("td", {}, el("b", {}, c.name), el("div", { class: "muted" }, short(c.keywords.slice(3).join(", "), 120))),
    el("td", { class: "n" }, fmt(c.items)), el("td", { class: "n" }, c.size), el("td", { class: "n" }, c.week),
    el("td", {}, c.hot ? el("span", { class: "badge" }, "HOT") : "",
      c.first_hot ? el("div", { class: "muted" }, `first hot ${c.first_hot}`) : "")));
  $("#topics").replaceChildren(
    el("p", { class: "muted" }, `Last day ${t.last_day}; ${fmt(t.general_items)} items in the general partition; `
      + `${fmt(t.earlier_partition_items)} items in partitions of earlier communities.`),
    el("table", {}, el("tr", {}, el("th", {}, "Community (strongest keyword points)"), el("th", { class: "n" }, "Items"),
      el("th", { class: "n" }, "Keyword points"), el("th", { class: "n" }, "Last 7 days"), el("th", {}, "Hot rule")), rows));
}

async function showTopic(label, offset = 0) {
  const t = await api(`/api/topics/${label}?limit=30&offset=${offset}`);
  const box = $("#topic-items");
  if (!offset) {
    box.replaceChildren(el("h3", {}, `Community ${label}: ${fmt(t.total)} items, newest first`),
      el("div", { class: "chips" }, t.keywords.map(k => el("span", { class: "chip", onclick: () => searchFor(k.text) }, `${k.text} (${fmt(k.n)})`))),
      el("ol", { class: "cards", id: "topic-list" }), el("div", { id: "topic-more" }));
  }
  for (const c of t.items) $("#topic-list").append(card(c));
  const more = $("#topic-more");
  more.replaceChildren();
  if (offset + t.items.length < t.total) more.append(el("button", { onclick: () => showTopic(label, offset + 30) }, "More items"));
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ------------------------------------------------------------------ sources
async function loadSources() {
  const list = await api("/api/sources");
  loaded.sources = true;
  $("#sources").replaceChildren(el("table", {},
    el("tr", {}, el("th", {}, "Source"), el("th", {}, "Type"), el("th", { class: "n" }, "Items"), el("th", {}, "Template terms (coverage)")),
    list.map(s => el("tr", {}, el("td", {}, s.name), el("td", {}, s.type), el("td", { class: "n" }, fmt(s.items)),
      el("td", {}, s.template_terms.length ? el("div", { class: "chips" }, s.template_terms.map(t =>
        el("span", { class: "chip plain", title: `b = ${t.b}` }, `${t.text} (${t.coverage.toFixed(2)})`)))
        : el("span", { class: "muted" }, s.items < 50 ? "fewer than 50 items: no source factor yet" : "none"))))));
}

// ------------------------------------------------------------------ maintenance
async function loadMaintenance() {
  const m = await api("/api/maintenance?days=60");
  const s = m.summary;
  const facts = [["Items in the collection", fmt(s.items)], ["Distinct terms", fmt(s.terms)],
    ["Keyword points", fmt(s.keyword_points)], ["Stored links", fmt(s.links)], ["Communities", s.communities],
    ["Near-duplicates", fmt(s.duplicates)], ["Days closed", `${s.days_closed} (first day ${s.start_date || "–"})`],
    ["Stream position", `${fmt(s.stream_pos)} of ${fmt(s.stream_last)}`],
    ["Last snapshot", `after day ${s.snapshot_days}`], ["Items in cold storage", fmt(s.cold_items)],
    ["Entries skipped with errors", s.errors]];
  $("#maint-summary").replaceChildren(el("dl", { class: "facts" }, facts.flatMap(([a, b]) => [el("dt", {}, a), el("dd", {}, b)])));
  $("#maint-days").replaceChildren(el("h3", {}, "Work per day (Section 5.3)"), el("table", {},
    el("tr", {}, ...["Day", "Items", "Collection", "Drifted terms", "Re-examined", "Changed", "Insert (s)", "Refresh (s)", "LPA (s)"]
      .map((h, i) => el("th", { class: i ? "n" : null }, h))),
    m.days.slice().reverse().map(d => el("tr", {}, el("td", {}, d.date), el("td", { class: "n" }, fmt(d.items)),
      el("td", { class: "n" }, fmt(d.collection)), el("td", { class: "n" }, fmt(d.drifted)), el("td", { class: "n" }, fmt(d.rechecked)),
      el("td", { class: "n" }, fmt(d.changed)), el("td", { class: "n" }, d.insert_s.toFixed(3)), el("td", { class: "n" }, d.refresh_s.toFixed(3)),
      el("td", { class: "n" }, d.lpa_s ? d.lpa_s.toFixed(3) : "")))));
}

$("#audit").addEventListener("click", async () => {
  $("#audit-result").textContent = "comparing every keyword set with a recomputation…";
  const r = await api("/api/maintenance/audit", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  $("#audit-result").textContent = `${(100 * r.same).toFixed(1)}% of ${fmt(r.items)} keyword sets equal a recomputation `
    + `with the current statistics; mean Jaccard ${r.jaccard.toFixed(4)} (${r.seconds} s).`;
});

// ------------------------------------------------------------------ links: #item/<id>, #search/<query>, #<tab>
(function route() {
  const h = decodeURIComponent(location.hash.slice(1));
  if (h.startsWith("item/")) openItem(Number(h.slice(5)));
  else if (h.startsWith("search/")) searchFor(h.slice(7));
  else if (["topics", "sources", "maintenance"].includes(h)) showTab(h);
})();
