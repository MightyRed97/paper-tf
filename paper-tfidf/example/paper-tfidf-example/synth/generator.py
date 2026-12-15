"""Generator of the simulated multi-source collection corpus with ground truth.

Each item has a source, a time, title/body/tags token sequences (already segmented and stop-word filtered),
a topic, a subtopic, possibly a secondary topic and an event, and, for reposts, the original it copies.
"""
import numpy as np
from . import vocab as VC

C_CORE, C_SUB, C_ALT, C_GEN, C_PLACE, C_COMP, C_BT, C_BS = range(8)
CLASS_NAMES = ["core", "sub", "alt", "general", "place", "company", "boiler-type", "boiler-source"]
N_DAYS = 546                     # 2025-01-01 .. 2026-06-30
N_TOPICS = len(VC.TOPICS)
N_SUBS = 4 * N_TOPICS


def zipf_p(n, s):
    p = 1.0 / np.arange(1, n + 1) ** s
    return p / p.sum()


class Vocab:
    def __init__(self, rng):
        self.tok, self.cls, self.topic, self.sub, self.canon = [], [], [], [], []
        self.index = {}

        def add(t, c, topic=-1, sub=-1, canon=-1):
            assert t not in self.index, t
            self.index[t] = len(self.tok)
            self.tok.append(t); self.cls.append(c); self.topic.append(topic); self.sub.append(sub)
            self.canon.append(canon)
            return self.index[t]

        self.core_ids, self.sub_ids = [], []
        for ti, (name, core, subs) in enumerate(VC.TOPICS):
            self.core_ids.append([add(t, C_CORE, ti) for t in core])
            ids = []
            for j, terms in enumerate(subs):
                ids.append([add(t, C_SUB, ti, 4 * ti + j) for t in terms])
            self.sub_ids.append(ids)
        self.alt_of = {}                       # canonical id -> list of alternative ids
        for canon, alts in VC.SYNONYMS.items():
            cid = self.index[canon]
            self.alt_of[cid] = [add(a, C_ALT, self.topic[cid], self.sub[cid], cid) for a in alts]
        self.gen_ids = [add(t, C_GEN) for t in VC.GENERAL]
        # entity pools: places and topic-specific companies with pinyin-like names
        names = set()

        def pname():
            while True:
                a, b = rng.choice(VC.SYLL, 2, replace=False)
                n = (a + b).capitalize()
                if n not in names:
                    names.add(n)
                    return n
        self.place_ids = [add(f"{pname()} {rng.choice(VC.PLACE_SUFFIX)}", C_PLACE) for _ in range(400)]
        self.comp_ids = []
        for ti in range(N_TOPICS):
            self.comp_ids.append([add(f"{pname()} {rng.choice(VC.COMPANY_SUFFIX[ti])}", C_COMP, ti)
                                  for _ in range(70)])
        self.bt_ids = {st: [add(t, C_BT) for t in VC.BOILER_TYPE[st]] for st in VC.STYPES}
        self._pname = pname
        self.add = add

    def finalize(self):
        self.cls = np.array(self.cls, dtype=np.int8)
        self.topic = np.array(self.topic, dtype=np.int16)
        self.sub = np.array(self.sub, dtype=np.int16)
        self.canon = np.array(self.canon, dtype=np.int32)
        self.V = len(self.tok)


class Source:
    pass


def topic_trend(day, ti, phase):
    if ti == 8:                                    # low-altitude economy emerges around day 150
        return 0.06 + 1.7 / (1.0 + np.exp(-(day - 150) / 25.0))
    if ti == 3:                                    # AI: early-2025 burst, slow growth
        return 1.0 + 1.3 * np.exp(-((day - 40) / 18.0) ** 2) + 0.3 * day / N_DAYS
    if ti == 10:                                   # data elements: steady growth
        return 0.6 + 0.9 * day / N_DAYS
    if ti == 15:                                   # coal and thermal power: decline
        return 1.35 - 0.85 * day / N_DAYS
    return 1.0 + 0.15 * np.sin(2 * np.pi * day / 365.0 + phase)


def generate(seed, scale=1.0):
    rng = np.random.default_rng(seed)
    vb = Vocab(rng)
    # ---------------- sources ----------------
    sources = []
    type_share = {"GOV": 0.22, "NEWS": 0.30, "ENT": 0.10, "ACAD": 0.12, "PAT": 0.10, "WECHAT": 0.16}
    leak = {"GOV": (0.85, 1.0), "NEWS": (0.5, 0.9), "ENT": (0.6, 0.9), "ACAD": (0.2, 0.4), "PAT": (0.9, 1.0),
            "WECHAT": (0.8, 1.0)}
    body_len = {"GOV": 230, "NEWS": 170, "ENT": 120, "ACAD": 105, "PAT": 125, "WECHAT": 200}
    for st in VC.STYPES:
        n = VC.N_SOURCES[st]
        vol = rng.lognormal(0, 0.5, n)
        vol = vol / vol.sum() * type_share[st]
        for k in range(n):
            s = Source()
            s.id = len(sources); s.stype = st; s.name = vb._pname(); s.vol = vol[k]
            conc = rng.choice([0.4, 1.5, 6.0], p=[0.3, 0.4, 0.3])      # specialized ... general sources
            s.tpref = rng.dirichlet(np.full(N_TOPICS, conc))
            s.tpref = 0.85 * s.tpref + 0.15 / N_TOPICS
            s.leak = rng.uniform(*leak[st])
            s.blen = body_len[st]
            s.bsrc = [vb.add(p.format(n=s.name), C_BS) for p in VC.BOILER_SRC_PATTERNS[st]]
            s.bsrc_p = rng.uniform(0.85, 1.0, len(s.bsrc))
            # preferred surface form of each synonym group
            s.form = {}
            for cid, alts in vb.alt_of.items():
                forms = [cid] + alts
                w = np.array([0.55] + [0.45 / len(alts)] * len(alts))
                w = rng.dirichlet(w * 4 + 0.2)
                s.form[cid] = (np.array(forms), w)
            sources.append(s)
    vb.finalize()
    S = len(sources)
    src_vol = np.array([s.vol for s in sources])
    src_type = np.array([VC.STYPES.index(s.stype) for s in sources])
    tpref = np.array([s.tpref for s in sources])               # S x T
    gen_p = zipf_p(len(vb.gen_ids), 1.05)
    gen_ids = np.array(vb.gen_ids)
    core_p = zipf_p(12, 1.0)
    sub_w = rng.dirichlet(np.full(4, 3.0), N_TOPICS)            # subtopic popularity per topic
    sub_term_p = zipf_p(5, 0.8)
    place_ids = np.array(vb.place_ids)
    phases = rng.uniform(0, 2 * np.pi, N_TOPICS)
    trend = np.array([[topic_trend(d, t, phases[t]) for t in range(N_TOPICS)] for d in range(N_DAYS)])
    base_pop = rng.dirichlet(np.full(N_TOPICS, 8.0))
    pop = trend * base_pop
    pop = pop / pop.sum(1, keepdims=True)                       # D x T

    items = []
    is_canon = np.zeros(vb.V, bool)
    is_canon[list(vb.alt_of.keys())] = True

    def form_map(src, toks, both):
        """map canonical synonym ids to the source's surface form; with `both`, alternate the forms."""
        out = toks.copy()
        present = is_canon[toks]
        if not present.any():
            return out
        for cid in np.unique(toks[present]).tolist():
            m = toks == cid
            forms, w = sources[src].form[cid]
            f = rng.choice(forms, p=w)
            out[m] = f
            if both and m.sum() >= 2:
                pos = np.flatnonzero(m)
                other = rng.choice(forms[forms != f])
                out[pos[1::2]] = other
        return out

    def topic_tokens(ti, sj, ent, n):
        """n tokens of a topical segment: core, subtopic, event entities and interleaved general words."""
        u = rng.random(n)
        pc, ps, pe = (0.25, 0.20, 0.05) if ent is not None else (0.27, 0.23, 0.0)
        out = gen_ids[rng.choice(len(gen_ids), n, p=gen_p)]
        mc = u < pc
        ms = (u >= pc) & (u < pc + ps)
        me = (u >= pc + ps) & (u < pc + ps + pe)
        out[mc] = np.array(vb.core_ids[ti])[rng.choice(12, mc.sum(), p=core_p)]
        # 90% of subtopic tokens from the item's subtopic, 10% from siblings
        k = ms.sum()
        sib = rng.random(k) < 0.10
        subs = np.where(sib, rng.integers(0, 4, k), sj % 4)
        terms = rng.choice(5, k, p=sub_term_p)
        out[ms] = np.array(vb.sub_ids[ti])[subs, terms]
        if ent is not None and me.any():
            out[me] = np.array(ent)[rng.integers(0, len(ent), me.sum())]
        return out

    def make_item(src, t, ti, sj, ev=None, ent=None):
        s = sources[src]
        both = rng.random() < 0.2
        sec = -1
        if rng.random() < 0.25:
            sec = int(rng.choice(N_TOPICS, p=s.tpref))
            if sec == ti:
                sec = -1
        # title
        nt = int(rng.integers(6, 13))
        title = topic_tokens(ti, sj, ent, nt)
        if ent is not None:
            title[rng.integers(0, nt)] = ent[rng.integers(0, len(ent))]
        # body
        L = int(np.clip(rng.lognormal(np.log(s.blen), 0.45), 30, 900))
        segs = []
        bt = vb.bt_ids[s.stype]
        leaked = rng.random() < s.leak
        if leaked:                                                  # header
            hdr = [x for x, p in zip(s.bsrc, s.bsrc_p) if rng.random() < p][:2]
            hdr += list(rng.choice(bt, min(len(bt), int(rng.integers(1, 3))), replace=False))
            segs.append(np.array(hdr, dtype=np.int64))
        # sentence-like segments: topical (main or secondary topic), general, or with an incidental entity
        ms = rng.integers(8, 19, size=L // 8 + 2)
        ms = ms[: int(np.searchsorted(np.cumsum(ms), L)) + 1]
        u = rng.random(len(ms))
        mode = np.where(u < 0.62, 0, np.where(u < 0.95, 1, 2))
        if sec >= 0:
            mode[u < 0.10] = 3
        mtok = np.repeat(mode, ms)
        seq = gen_ids[rng.choice(len(gen_ids), len(mtok), p=gen_p)]          # general words by default
        k0 = int((mtok == 0).sum())
        if k0:
            seq[mtok == 0] = topic_tokens(ti, sj, ent, k0)
        k3 = int((mtok == 3).sum())
        if k3:
            seq[mtok == 3] = topic_tokens(sec, 4 * sec + int(rng.integers(0, 4)), None, k3)
        starts = np.r_[0, np.cumsum(ms)[:-1]]
        for st_, md in zip(starts.tolist(), mode.tolist()):
            if md == 2:                                             # incidental entity mention (noise)
                e = (int(rng.choice(place_ids)) if rng.random() < 0.5 else
                     int(vb.comp_ids[int(rng.integers(0, N_TOPICS))][int(rng.integers(0, 70))]))
                seq[st_ + int(rng.integers(0, 5))] = e
        segs.append(seq)
        if leaked:                                                  # footer
            ftr = list(rng.choice(bt, min(len(bt), int(rng.integers(2, 4))), replace=False))
            ftr += [x for x, p in zip(s.bsrc, s.bsrc_p) if rng.random() < p][2:] + [s.bsrc[0]]
            segs.append(np.array(ftr, dtype=np.int64))
        body = np.concatenate(segs)
        # tags: author keywords of journal abstracts, subject words of some government documents
        tags = np.zeros(0, dtype=np.int64)
        if s.stype == "ACAD" or (s.stype == "GOV" and rng.random() < 0.4):
            nk = int(rng.integers(3, 7)) if s.stype == "ACAD" else int(rng.integers(2, 4))
            pool = np.array(vb.sub_ids[ti][sj % 4] + vb.core_ids[ti][:6])
            pw = np.concatenate([sub_term_p * 0.6, core_p[:6] / core_p[:6].sum() * 0.4])
            tags = rng.choice(pool, nk, replace=False, p=pw)
            if ent is not None and rng.random() < 0.5:
                tags = np.append(tags, ent[0])
        title = form_map(src, title, False)
        body = form_map(src, body, both)
        tags = form_map(src, tags, False)
        return dict(src=src, t=t, topic=ti, sub=sj, sec=sec, event=-1 if ev is None else ev, dup_of=-1,
                    title=title.astype(np.int32), body=body.astype(np.int32), tags=tags.astype(np.int32),
                    leaked=leaked)

    def pick_source(types=None):
        p = src_vol.copy()
        if types is not None:
            p = p * np.isin(src_type, [VC.STYPES.index(x) for x in types])
        return int(rng.choice(S, p=p / p.sum()))

    # ---------------- regular items ----------------
    for d in range(N_DAYS):
        wd = (d + 2) % 7                                           # 2025-01-01 was a Wednesday
        lam = 125 * scale * (0.45 if wd >= 5 else 1.0) * (1 + 0.35 * d / N_DAYS)
        for _ in range(rng.poisson(lam)):
            src = pick_source()
            p = tpref[src] * pop[d]
            ti = int(rng.choice(N_TOPICS, p=p / p.sum()))
            sj = 4 * ti + int(rng.choice(4, p=sub_w[ti]))
            items.append(make_item(src, d + rng.random(), ti, sj))
    # ---------------- events ----------------
    events = []
    n_ev = int(900 * scale)
    comp_p = zipf_p(70, 0.7)
    place_p = zipf_p(400, 0.6)
    for e in range(n_ev):
        d0 = int(rng.integers(0, N_DAYS - 5))
        ti = int(rng.choice(N_TOPICS, p=pop[d0]))
        sj = 4 * ti + int(rng.choice(4, p=sub_w[ti]))
        ent = [int(place_ids[rng.choice(400, p=place_p)]), int(vb.comp_ids[ti][rng.choice(70, p=comp_p)])]
        size = int(min(150, 3 + rng.lognormal(np.log(8), 0.8)))
        dur = float(min(40, rng.lognormal(np.log(4), 0.8)))
        events.append(dict(topic=ti, sub=sj, ent=ent, start=d0, dur=dur, size=size))
        for _ in range(size):
            t = min(N_DAYS - 1e-3, d0 + rng.exponential(dur / 2) if rng.random() < 0.7 else d0 + rng.random() * dur)
            src = pick_source(["NEWS", "GOV", "ENT", "WECHAT"])
            items.append(make_item(src, t, ti, sj, e, ent))
    # ---------------- reposts ----------------
    n_orig = len(items)
    reposts = []
    for i in range(n_orig):
        it = items[i]
        if VC.STYPES[src_type[it["src"]]] not in ("GOV", "NEWS", "WECHAT"):
            continue
        p_rep = 0.30 if it["event"] >= 0 else 0.12
        if rng.random() >= p_rep:
            continue
        for _ in range(int(rng.integers(1, 4))):
            src = pick_source(["NEWS", "WECHAT"])
            if src == it["src"]:
                continue
            t = it["t"] + rng.uniform(0.01, 3.0)
            if t >= N_DAYS:
                continue
            s = sources[src]
            # strip the original's boilerplate, edit a few words, maybe truncate, add new boilerplate
            body = it["body"][~np.isin(vb.cls[it["body"]], [C_BT, C_BS])].copy()
            ed = rng.random(len(body)) < 0.03
            body[ed] = gen_ids[rng.choice(len(gen_ids), ed.sum(), p=gen_p)]
            if rng.random() < 0.25:
                body = body[: max(20, int(len(body) * rng.uniform(0.7, 0.95)))]
            leaked = rng.random() < s.leak
            if leaked:
                bt = vb.bt_ids[s.stype]
                hdr = np.array([s.bsrc[0]] + list(rng.choice(bt, 2, replace=False)))
                ftr = np.array(list(rng.choice(bt, 2, replace=False)) + s.bsrc[1:])
                body = np.concatenate([hdr, body, ftr])
            title = it["title"].copy()
            if rng.random() < 0.3:
                g = np.flatnonzero(vb.cls[title] == C_GEN)
                if len(g):
                    title[g[0]] = gen_ids[rng.choice(len(gen_ids), p=gen_p)]
            reposts.append(dict(src=src, t=t, topic=it["topic"], sub=it["sub"], sec=it["sec"],
                                event=it["event"], dup_of=i, title=title, body=body.astype(np.int32),
                                tags=np.zeros(0, dtype=np.int32), leaked=leaked))
    items.extend(reposts)
    order = np.argsort([it["t"] for it in items], kind="stable")
    newid = np.empty(len(items), dtype=np.int64)
    newid[order] = np.arange(len(items))
    items = [items[i] for i in order]
    for it in items:
        if it["dup_of"] >= 0:
            it["dup_of"] = int(newid[it["dup_of"]])
    return Corpus(vb, sources, items, events, rng)


class Corpus:
    def __init__(self, vb, sources, items, events, rng):
        self.vb, self.sources, self.items, self.events = vb, sources, items, events
        n = len(items)
        self.N = n
        self.src = np.array([it["src"] for it in items], dtype=np.int32)
        self.t = np.array([it["t"] for it in items])
        self.day = self.t.astype(np.int32)
        self.topic = np.array([it["topic"] for it in items], dtype=np.int32)
        self.sub = np.array([it["sub"] for it in items], dtype=np.int32)
        self.sec = np.array([it["sec"] for it in items], dtype=np.int32)
        self.event = np.array([it["event"] for it in items], dtype=np.int32)
        self.dup_of = np.array([it["dup_of"] for it in items], dtype=np.int32)
        root = np.arange(n)
        for i in range(n):
            if self.dup_of[i] >= 0:
                root[i] = root[self.dup_of[i]]
        self.root = root
        self.stype = np.array([VC.STYPES.index(sources[s].stype) for s in self.src], dtype=np.int32)
        self.gold = [self._gold(it) for it in items]

    def _gold(self, it):
        """analyst keywords: event entities, subtopic terms and salient core terms present in the item."""
        vb = self.vb
        toks = np.concatenate([it["title"], it["title"], it["title"], it["tags"], it["tags"], it["tags"],
                               it["body"]])
        u, c = np.unique(toks, return_counts=True)
        cls = vb.cls[u]
        canon = np.where(vb.canon[u] >= 0, vb.canon[u], u)
        topic = vb.topic[canon]
        sub = vb.sub[canon]
        ent = set()
        if it["event"] >= 0:
            ent = set(self.events[it["event"]]["ent"])
        score = np.zeros(len(u))
        is_ent = np.array([x in ent for x in u])
        score[is_ent] = 1000 + c[is_ent]
        m_sub = (sub == it["sub"]) & ((cls == C_SUB) | (cls == C_ALT))
        score[m_sub] = 500 + c[m_sub]
        m_core = (topic == it["topic"]) & (sub < 0) & ((cls == C_CORE) | (cls == C_ALT)) & (c >= 3)
        score[m_core] = 100 + c[m_core]
        sel = np.flatnonzero(score > 0)
        sel = sel[np.argsort(-score[sel], kind="stable")][:10]
        return u[sel].astype(np.int32)
