"""Print the tables of Section 7 from the result files, as Markdown.

    python -m experiments.tables              # reads results/
    python -m experiments.tables my_results

Values are means over the streams found (the paper uses the 15 streams of seeds 101-115, and seeds
101-103 for the ablation and the sensitivity study), rounded half-up; F1 is computed from the rounded
precision and recall, as in the paper. Times come from results/timing_s<seed>.json when it exists.
"""
import glob
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

TYPES = ["GOV", "NEWS", "ENT", "ACAD", "PAT", "WECHAT"]
TYPE_NAMES = {"GOV": "Government portals", "NEWS": "News websites", "ENT": "Enterprise announcements",
              "ACAD": "Journal abstracts", "PAT": "Patent abstracts", "WECHAT": "WeChat official accounts",
              "All": "All"}
KW = [("TF", "TF, field-weighted counts"), ("TextRank", "TextRank"), ("TF-IDF", "Plain TF-IDF"),
      ("Proposed", "Proposed method"), ("w/o field weights", "Proposed without field weights"),
      ("w/o sublinear TF", "Proposed without sublinear TF"), ("w/o source factor", "Proposed without source factor"),
      ("Maintained (lazy)", "Proposed, kept by the lazy refresh"),
      ("Frozen at insertion", "Proposed, kept from insertion")]
REL = [("VSM (all terms)", "Cosine, plain TF-IDF"), ("VSM, proposed weights", "Cosine, proposed weights"),
       ("LSA (128 dims)", "LSA, 128 dimensions"), ("Keyword Jaccard", "Jaccard of keyword sets"),
       ("KP relation, direct", "Eq. (8), mu = 0, all items"),
       ("KP relation + association", "Eq. (8), mu = 0.5, all items"), ("Dynamic graph", "Dynamic graph links")]
SEARCH = [("BM25", "BM25, full-text index"), ("VSM", "Cosine, plain TF-IDF"), ("KP index", "Graph: keyword postings"),
          ("KP + association", "Graph: with association, mu_Q = 0.5"),
          ("KP + association + links", "Graph: with association and links"),
          ("Hybrid (RRF)", "Fusion of BM25 and graph, Eq. (16)")]
DUP = [("Exact hash", "Exact hash of the body"), ("SimHash (k = 3)", "SimHash, 64 bits, k = 3"),
       ("Proposed (graph gate + check)", "Proposed check, Eq. (12)")]
ABL = [("abl_nosrc", "Without source factor"), ("abl_nofield", "Without field weights"),
       ("abl_nosub", "Without sublinear TF"), ("abl_norefresh", "Without lazy refresh"),
       ("abl_linkassoc", "Links with mu_L = 0.5"), ("abl_nocap", "Without posting window")]
SENS = [("K", (5, 8, 12, 15), 10), ("eps", (0.02, 0.1, 0.2, 0.4), 0.05), ("P", (50, 100, 200, 800), 400),
        ("tb", (0.1, 0.2, 0.5, 0.8), 0.3)]


def hu(x, nd=3):
    """Half-up rounding to nd decimals, as a string."""
    q = Decimal(1).scaleb(-nd) if nd > 0 else Decimal(1)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def fint(x):
    return f"{int(Decimal(repr(float(x))).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}"


def load(R, tag):
    out = {}
    for f in sorted(glob.glob(os.path.join(R, f"{tag}_s*.json"))):
        out[int(f.split("_s")[-1].split(".")[0])] = json.load(open(f))
    return out


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main(R="results"):
    main_runs = load(R, "main")
    if not main_runs:
        print(f"no results in {R}/ (run python -m experiments.run_seed 104 first)")
        return
    seeds = sorted(main_runs)
    M = [main_runs[s] for s in seeds]
    full = [m for m in M if m.get("mode") == "full"]

    def mean(f, runs=None):
        return float(np.mean([f(m) for m in (runs or M)]))

    def ms(f, nd=3, runs=None):
        a = np.array([f(m) for m in (runs or M)], dtype=float)
        sd = a.std(ddof=1) if len(a) > 1 else 0.0
        return f"{hu(a.mean(), nd)} ± {hu(sd, nd)}"

    Ns = {s: main_runs[s]["corpus"]["All"]["items"] for s in seeds}
    rep = sorted(seeds, key=lambda s: (Ns[s], s))[len(seeds) // 2]
    REP = main_runs[rep]
    tim_f = os.path.join(R, f"timing_s{rep}.json")
    tim = json.load(open(tim_f)) if os.path.exists(tim_f) else None
    print(f"Streams: {len(seeds)} (seeds {', '.join(map(str, seeds))}); reported stream: seed {rep}, "
          f"{Ns[rep]:,} items; timings: {'timing_s%d.json' % rep if tim else 'none'}\n")

    print("Table 1. Composition of the replayed streams\n")
    rows = []
    for t in TYPES + ["All"]:
        c = lambda m: m["corpus"][t]
        rows.append([TYPE_NAMES[t], M[0]["corpus"][t]["sources"], fint(mean(lambda m: c(m)["items"])),
                     hu(100 * mean(lambda m: c(m)["share"]), 1), hu(mean(lambda m: c(m)["tokens"]), 1),
                     hu(100 * mean(lambda m: c(m)["tags"]), 1), hu(100 * mean(lambda m: c(m)["leaked"]), 1),
                     hu(100 * mean(lambda m: c(m)["dup"]), 1), hu(100 * mean(lambda m: c(m)["event"]), 1)])
    print(table(["Source type", "Sources", "Items", "Share (%)", "Words per item", "With tags (%)",
                 "Template leaked (%)", "Reposts (%)", "Event items (%)"], rows) + "\n")

    print("Table 3. Keyword extraction against the reference keywords\n")
    rows = []
    for key, name in KW:
        if key not in M[0]["kw"]:
            continue
        v = {k: float(hu(mean(lambda m: m["kw"][key][k]))) for k in ("P@5", "R@5", "P@10", "R@10")}
        f5 = 2 * v["P@5"] * v["R@5"] / (v["P@5"] + v["R@5"])
        f10 = 2 * v["P@10"] * v["R@10"] / (v["P@10"] + v["R@10"])
        rows.append([name, hu(v["P@5"]), hu(v["R@5"]), hu(f5), hu(v["P@10"]), hu(v["R@10"]), hu(f10),
                     hu(100 * mean(lambda m: m["kw"][key]["boiler@10"]), 1)])
    print(table(["Method", "P@5", "R@5", "F1@5", "P@10", "R@10", "F1@10", "Template words (%)"], rows) + "\n")

    print("Table 4. Related-item discovery for 1,000 items per stream (mean ± sd over the streams)\n")
    uniq = hu(mean(lambda m: m["corpus"]["All"]["uniq"]), 1)
    links = hu(mean(lambda m: m["index"]["links"] / m["corpus"]["All"]["items"]), 1)
    stored = {"VSM (all terms)": f"{uniq} terms", "VSM, proposed weights": f"{uniq} terms",
              "LSA (128 dims)": "128 values", "Keyword Jaccard": "10 points", "KP relation, direct": "10 points",
              "KP relation + association": "10 points", "Dynamic graph": f"{links} links"}
    rows = []
    for key, name in REL:
        if key not in M[0]["related"]:
            continue
        t = hu(tim["related_ms"][key], 2) if tim else "–"
        rows.append([name, ms(lambda m: m["related"][key]["P10"]), ms(lambda m: m["related"][key]["nDCG10"]),
                     ms(lambda m: m["related"][key]["EventR10"]), stored[key], t])
    print(table(["Method", "P@10", "nDCG@10", "Event recall@10", "Stored per item", "Time (ms)"], rows) + "\n")

    print("Table 5. Maintenance of the keyword sets (agreement at the end of the stream; work per day over "
          "the last 90 days)\n")
    last = lambda m: m["stream"]["ckpt"][-1]
    rk = mean(lambda m: np.mean(m["stream"]["day_recheck"][-90:]))
    n_end = REP["stream"]["day_N"][-1]
    t_maint = hu(np.mean(tim["day_maint"][-90:]), 2) if tim else "–"
    rows = [["Keep keyword sets from insertion", hu(100 * mean(lambda m: last(m)["same_frozen"]), 1),
             hu(mean(lambda m: last(m)["jac_frozen"]), 4), "0", "0"],
            ["Lazy refresh (proposed)", hu(100 * mean(lambda m: last(m)["same_lazy"]), 1),
             hu(mean(lambda m: last(m)["jac_lazy"]), 4), fint(rk), t_maint],
            ["Recompute all keyword sets nightly", "100.0", "1.0000", fint(n_end),
             hu(tim["exact_all_s"], 1) if tim else "–"],
            ["Rebuild the graph nightly", "100.0", "1.0000", fint(n_end),
             hu(tim["rebuild"]["1.0"]["t"], 1) if tim else "–"]]
    print(table(["Policy", "Sets equal to recomputation (%)", "Mean Jaccard", "Items re-examined per day",
                 "Time per day (s)"], rows) + "\n")
    if tim:
        di, dm = np.array(tim["day_ins"][-90:]), np.array(tim["day_maint"][-90:])
        print(f"Insertion: {hu(tim['ins_ms']['p50'], 2)} ms median, {hu(tim['ins_ms']['p99'], 2)} ms at the 99th "
              f"percentile; a day of updates: {hu((di + dm).mean(), 2)} s (last 90 days); full rebuild at a quarter "
              f"of the stream: {hu(tim['rebuild']['0.25']['t'], 1)} s.\n")

    print("Table 6. Search (100 event and 100 topic queries per stream)\n")
    rows = []
    for key, name in SEARCH:
        e = lambda m, k: m["search"]["event"][key][k]
        t = hu((tim["search_ms"]["event"][key]["ms"] + tim["search_ms"]["sub"][key]["ms"]) / 2, 2) if tim else "–"
        rows.append([name, hu(mean(lambda m: e(m, "P10"))), hu(mean(lambda m: e(m, "nDCG10"))),
                     hu(mean(lambda m: e(m, "R"))), hu(mean(lambda m: m["search"]["sub"][key]["R"])), t])
    print(table(["Method", "Event P@10", "Event nDCG@10", "Event R@100", "Topic R-precision", "Time (ms)"], rows) + "\n")

    if full and "Exact hash" in full[0]["dedup"]:
        print(f"Table 7. Detection of reposts ({fint(mean(lambda m: m['dedup']['_true'], full))} reposts per stream)\n")
        rows = []
        for key, name in DUP:
            P = float(hu(mean(lambda m: m["dedup"][key]["P"], full)))
            Rr = float(hu(mean(lambda m: m["dedup"][key]["R"], full)))
            f = 2 * P * Rr / (P + Rr) if P + Rr > 0 else 0.0
            saved = "–" if key.startswith("SimHash") else hu(100 * mean(lambda m: m["dedup"][key]["saved"], full), 1)
            rows.append([name, fint(mean(lambda m: m["dedup"][key]["flagged"], full)), hu(P), hu(Rr), hu(f), saved])
        print(table(["Method", "Flagged items", "Precision", "Recall", "F1", "Body text saved (%)"], rows) + "\n")

    print("Storage (Fig. 7(a)): blocks of 32 items read per request\n")
    rows = []
    for lay in ("Arrival order", "By source", "By keyword community"):
        s = lambda m, k: m["storage"][lay][k]
        rows.append([lay, hu(mean(lambda m: s(m, "related")), 1), hu(mean(lambda m: s(m, "subtopic")), 1),
                     hu(mean(lambda m: s(m, "day")), 1)])
    print(table(["Placement", "Item and its links", "Subtopic over 30 days", "All items of a day"], rows) + "\n")
    print(f"Communities: {hu(mean(lambda m: m['index']['n_communities']), 1)} per stream; NMI of partition and "
          f"topic {hu(mean(lambda m: m['nmi_part_topic']))}, and subtopic {hu(mean(lambda m: m['nmi_part_sub']))}; "
          f"items in the general partition {hu(100 * mean(lambda m: m['storage']['misc_share']), 2)}%.\n")

    def metrics(runs):
        g = lambda f: float(np.mean([f(m) for m in runs]))
        return dict(kw=g(lambda m: m["kw"]["Maintained (lazy)"]["P@10"]),
                    tmpl=g(lambda m: 100 * m["kw"]["Maintained (lazy)"]["boiler@10"]),
                    ndcg=g(lambda m: m["related"]["Dynamic graph"]["nDCG10"]),
                    erec=g(lambda m: m["related"]["Dynamic graph"]["EventR10"]),
                    ev=g(lambda m: m["search"]["event"]["Hybrid (RRF)"]["nDCG10"]),
                    top=g(lambda m: m["search"]["sub"]["KP + association"]["R"]),
                    rep=g(lambda m: m["dedup"]["Proposed (graph gate + check)"]["R"]),
                    rechk=g(lambda m: np.mean(m["stream"]["day_recheck"][-90:])),
                    same=g(lambda m: 100 * m["stream"]["ckpt"][-1]["same_lazy"]),
                    blocks=g(lambda m: m["storage"]["By keyword community"]["related"]))

    def row(name, v):
        return [name, hu(v["kw"]), hu(v["ndcg"]), hu(v["erec"]), hu(v["ev"]), hu(v["top"]), hu(v["rep"]),
                fint(v["rechk"])]

    base_seeds = [s for s in (101, 102, 103) if s in main_runs]
    abl = {tag: load(R, tag) for tag, _ in ABL}
    if base_seeds and any(abl.values()):
        print(f"Table 8. Ablation on seeds {', '.join(map(str, base_seeds))}\n")
        rows = [row("Full method", metrics([main_runs[s] for s in base_seeds]))]
        for tag, name in ABL:
            runs = [abl[tag][s] for s in base_seeds if s in abl[tag]]
            if len(runs) == len(base_seeds):
                rows.append(row(name, metrics(runs)))
        print(table(["Variant", "Keyword P@10", "Links nDCG@10", "Links event recall", "Event queries nDCG@10",
                     "Topic queries R-prec.", "Repost recall", "Re-examined per day"], rows) + "\n")
    if base_seeds:
        rows = []
        base = metrics([main_runs[s] for s in base_seeds])
        for p, vals, default in SENS:
            pts = {default: base}
            for v in vals:
                runs = load(R, f"{p}{v}")
                if all(s in runs for s in base_seeds):
                    pts[v] = metrics([runs[s] for s in base_seeds])
            for v in sorted(pts):
                m = pts[v]
                rows.append([f"{p} = {v}" + (" (default)" if v == default else ""), hu(m["kw"]), hu(m["tmpl"], 1),
                             hu(m["erec"]), hu(m["same"], 1), fint(m["rechk"]), hu(m["blocks"], 1)])
        if len(rows) > 4:
            print(f"Sensitivity (Fig. 8) on seeds {', '.join(map(str, base_seeds))}\n")
            print(table(["Setting", "Keyword P@10", "Template words (%)", "Links event recall",
                         "Sets equal to recomputation (%)", "Re-examined per day", "Blocks, item and links"], rows))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
