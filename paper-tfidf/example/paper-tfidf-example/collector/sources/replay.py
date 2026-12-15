"""A generated stream as a source (Section 7.1 of the paper): the 36 sources of the calibrated replays,
with items that arrive at their simulated times from 1 January 2025 on.

The entries carry the words of each field already segmented (as numbers into the replay's vocabulary,
which is the first entry), and the labels the generator knows: topic, subtopic, event and the original
of a repost. The sources and the vocabulary are registered before the first item, so that the engine
numbers terms and sources as the experiments do; a full replay into an empty collection therefore gives
the same graph as `python -m experiments.run_seed <seed>`.
"""
import datetime as dt

from synth import generate, vocab as VC

EPOCH = dt.datetime(2025, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()


def source_name(src):
    """The name a source gives itself in its template text, e.g. "Baiyun Daily" for a news website."""
    return VC.BOILER_SRC_PATTERNS[src.stype][0].format(n=src.name)


def entries(seed, scale=1.0, days=None):
    """Stream entries (kind, data, ts, url) of a generated stream, in arrival order."""
    C = generate(seed, scale)
    name = f"replay:{seed}"
    yield ("sources", {"sources": [dict(key=f"{name}:{s.id}", name=source_name(s), type=s.stype)
                                   for s in C.sources]}, EPOCH, None)
    yield ("vocab", {"name": name, "words": list(C.vb.tok)}, EPOCH, None)
    last = None
    for i, it in enumerate(C.items):
        if days is not None and C.day[i] >= days:
            break
        ts = EPOCH + float(C.t[i]) * 86400.0
        labels = dict(topic=VC.TOPICS[it["topic"]][0], subtopic=int(it["sub"]),
                      subtopic_terms=VC.TOPICS[it["topic"]][2][it["sub"] % 4][:3],
                      event=None if it["event"] < 0 else int(it["event"]),
                      event_names=None if it["event"] < 0 else [C.vb.tok[t] for t in C.events[it["event"]]["ent"]],
                      repost_of=None if it["dup_of"] < 0 else int(it["dup_of"]),
                      template_leaked=bool(it["leaked"]), generator_index=i)
        url = f"replay://{seed}/{i}"
        data = dict(connector="replay", source=f"{name}:{it['src']}", vocab=name, url=url, labels=labels,
                    fields={k: it[k].tolist() for k in ("title", "tags", "body")})
        last = ts
        yield ("item", data, ts, url)
    if last is not None:
        date = dt.datetime.fromtimestamp(last, dt.timezone(dt.timedelta(hours=8))).date().isoformat()
        yield ("close_day", {"date": date}, last, None)


def append(stream, seed, scale=1.0, days=None, log=print):
    """Append a generated stream to the stream in one transaction; returns the number of items."""
    count = [0]

    def items():
        for e in entries(seed, scale, days):
            count[0] += e[0] == "item"
            yield e
    stream.append_all(items(), log=log)
    return count[0]
