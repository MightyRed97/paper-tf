# Data collection system with TF-IDF keyword points and a dynamic data link graph

This is a working example of the system described in the paper *A Study of a Keyword Extraction Method Using TF-IDF in a Data Collection System and a Dynamic Data Link Graph Generation Method Based on It* (folder [`paper-tfidf`](../paper-tfidf/)). The paper is a teaching example: its authors, institutions, dataset and results are fictional. This code is real and runs. It does three things:

- It implements the method of Sections 4 and 5. Each item gets ten keyword points from a field-weighted, source-aware TF-IDF. Keyword points are related through their co-occurrence, and items through the keyword points they share. The dynamic data link graph links items as they arrive and keeps itself current with a lazy refresh. It also merges reposts, groups keyword points into communities for storage placement, and serves search.
- It runs the data collection system of Section 6 on one computer. Connectors collect from websites, feeds, JSON interfaces and files. A processing layer applies extraction templates and segments Chinese text with jieba. The graph engine consumes the item stream, the graph is stored in six SQLite tables, and a REST interface serves a web console.
- It reproduces the experiments of Section 7. Replaying the generated streams gives exactly the result files behind the paper's tables. The paper's own result files are included in [`experiments/paper_results/`](experiments/paper_results/), so you can compare.

| Folder | Contents |
|---|---|
| [`kpgraph/`](kpgraph/) | The method: keyword extraction, relation model and dynamic graph (numpy only). [`listings.py`](kpgraph/listings.py) holds the paper's Listings 1–3 verbatim. |
| [`collector/`](collector/) | The collection system: connectors and scheduler, processing, the item stream, the graph engine service, storage, REST interface and console (standard library + numpy + jieba). |
| [`synth/`](synth/) | The generator of the calibrated replay streams of Section 7.1. |
| [`experiments/`](experiments/) | Replays, baselines and tables of Section 7, and the paper's result files. |
| [`config/`](config/) | Segmentation dictionary, stop words and an example source configuration. |
| [`examples/`](examples/) | A sample website and files to import, for trying the connectors. Every name and text in them is fictional. |
| [`tests/`](tests/) | Unit and end-to-end tests. |

## Installation

You need Python 3.10 or later; the example was developed with Python 3.15.2, numpy 2.5.4, jieba 0.42.1, scipy 1.18.1 and scikit-learn 1.9.1 on Windows 11.

```
pip install -r requirements.txt
```

Only numpy is needed for the method and the system. jieba segments Chinese text; without it, a simple segmenter keeps only the Chinese words that are in the dictionary, and every Latin word (enough to try the system, not for real collections). scipy and scikit-learn are used by the experiments only. Run all commands from this folder.

## Running without internet

Nothing in the example needs the internet except collecting from real websites. For a Windows computer (64-bit) without internet, the folder [`offline/`](offline/) holds a kit: Python 3.15.2 with every package of `requirements.txt` already installed. Nothing has to be installed on the other computer, and a Python already installed there is not used or changed. Copy the whole folder (about 315 MB) and double-click `offline\demo.bat` for the quick start below, or use `offline\python.bat` in place of `python` in every command. [`offline/README.md`](offline/README.md) explains the kit, how to rebuild it, and how to prepare a computer with another system.

## Quick start: a replayed collection in the console

```
python -m collector demo
```

This generates the first 120 days of stream 104 (the reported stream of the paper, 19,399 items), replays them into a new collection in `data/` and builds the graph. That takes about two minutes. It then opens the console at http://127.0.0.1:8000/. Ctrl+C stops it and writes a snapshot; the next `python -m collector demo` starts at once. Use `--days 546` for the whole stream (95,691 items, about 6 minutes, 1 GB of disk).

The replay is the paper's evaluation data. Its words are English glosses of segmented Chinese words, as in Section 7.1, so an item reads like `development · feature · express package · drone delivery · …`. Each item carries the labels the generator knows (topic, subtopic, event, original of a repost), which the item view shows, so you can see whether the graph got it right. Things to try:

- **Search** `Tianji AI Technology computer vision`, the two names of an event of February 2025 with a term of its subtopic. All ten first results belong to the event, and reposts appear once, under their original ("also carried by"). The ranking menu switches between the fusion of BM25 and graph search (Eq. 16), graph search alone (Eq. 15) and BM25 alone. The input suggests known terms as you type.
- **Open an item.** You see its keyword points with their weights (Eq. 6) and a graph of the item, its keyword points and its links. A link is placed at the angle of the keyword points it shares. Click an item in the graph to open it and add its links. The view also lists the links with the keyword points they share, the reposts, the storage partition, and the storage blocks read for the item and its links (Section 7.6). For the item above, that is 7 blocks with placement by community against 11 in arrival order.
- **Topics** lists the keyword communities (Eq. 13) with their strongest keyword points and items. The community of the low-altitude economy shows "first hot 2025-04-10", the date at which the hot rule of Section 5.7 flags it in Fig. 7(c) of the paper.
- **Sources** lists, for each source, the template terms that the source factor of Eq. (4) suppresses, for example "Nanli portal" and "Nanli general office" for a government portal, with their coverage.
- **Maintenance** shows the work of the lazy refresh per day: drifted terms (Eq. 10), items re-examined by the boundary test (Eq. 11) and items whose keyword set changed. Its button compares every keyword set with a recomputation, as in Table 5.

## Collecting text

The folder [`examples/site`](examples/site/) is a small website of a fictional city, 秦源市. It has four notices of its bureau of industry and information technology with an extraction template, an RSS feed of the city's newspaper (one of its items reposts a notice), and a JSON interface with three patent abstracts. [`examples/inbox`](examples/inbox/) holds two enterprise announcements to import. To collect them:

```
python -m collector demo-site                   # in a second terminal: the site on port 8765
python -m collector --data data-live init --sources config/sources.example.json
python -m collector --data data-live collect    # 4 notices, 5 news items, 3 patents, 2 announcements
python -m collector --data data-live run
python -m collector --data data-live search "无人机配送"
python -m collector --data data-live serve      # the console on port 8000
```

`serve --collect` also runs the connectors at the intervals of the configuration, and closes each day at 01:00 if no item of the new day has closed it already. A source in [`config/sources.example.json`](config/sources.example.json) has a key, a name, a type (GOV, NEWS, ENT, ACAD, PAT, WECHAT) and a connector:

| connector | settings |
|---|---|
| `web` | `start`: list pages; `link_pattern`: regular expression of the article URLs; `max_pages`; `template`: a selector per field (`title`, `body`, `tags`, `published`) and `remove`, the selectors of the parts to drop. Selectors are tags, `#id`, `.class` and `[attr=value]`, combined with spaces; `@attr` at the end takes an attribute, as in `meta[name=keywords]@content`. |
| `rss` | `url` of an RSS 2.0 or Atom feed. |
| `json` | `url`, `items` (the dot path to the list of records) and `fields`, the record field for each of `title`, `body`, `tags`, `url` and `published`. |
| `files` | `path` of a folder; `.txt`, `.md`, `.html` and `.docx` files are imported, and a changed file is imported again as a new item. `python -m collector import FOLDER --source KEY --type ENT` imports a folder once. |

Each source can also set `delay`, the minimum time between two requests to the same host (1 s by default; the sources of one site share it), and `interval_minutes`. The fetcher obeys robots.txt, which it reads again after an hour, and identifies itself as `kpgraph-collector/1.0`. Collect only from sites whose terms allow it.

Text is segmented as in Section 4.1. jieba runs with the dictionary [`config/userdict.txt`](config/userdict.txt), which holds the 16 topics of the paper in Chinese, places, and the fictional organizations of the sample site. A part-of-speech filter keeps nouns, verbal nouns, place and organization names, other proper nouns, abbreviations and English terms. Stop words ([`config/stopwords.txt`](config/stopwords.txt)) and single characters outside the dictionary are removed. The dictionary matters. Without it, jieba splits 新能源汽车 into 新能源 and 汽车, and it tags many company names it does not know as person names, which the filter drops: 比亚迪, for example, which is not in the dictionary. Add the companies and places you follow to the dictionary.

With only a few items, the statistics are weak. The IDF cannot yet tell general words from specific ones (项目 and 公司 become keyword points of the sample items), and the source factor stays off until a source has 50 items. On the sample site you see the pipeline at work: templates, connectors, segmentation, links and the repost detected by Eq. (12). The replay shows the method at the scale of the paper.

## Commands

| command | what it does |
|---|---|
| `demo [--days N] [--seed S] [--port P]` | init, replay and serve, in one step |
| `init [--sources FILE] [--param K=12] [--seed S] [--no-jieba]` | create a collection; `--param` overrides a parameter of [`kpgraph/config.py`](kpgraph/config.py) |
| `replay --seed S [--days N] [--scale X]` | append a generated stream to the item stream of a new collection |
| `collect [--source KEY]` | run the connectors once |
| `import FOLDER --source KEY [--type T]` | import the files of a folder |
| `run` | apply the stream to the graph, then write a snapshot |
| `serve [--port P] [--collect]` | graph engine, REST interface and console |
| `search "QUERY" [--mode fused\|graph\|bm25]`, `item ID`, `stats`, `topics`, `sources` | read the graph from the command line |
| `delete ID ...` | delete items (Section 5.7) |
| `retire --days N` | move items that are more than N days older than the newest item to cold storage, when none of their links leads to an item of those last N days |
| `demo-site [--port P]` | serve the sample website |

All commands take `--data DIR` (default `data`). The graph engine of a collection runs in one process at a time: `run`, `serve` and the reading commands take the lock `engine.lock`. While `serve` runs, use the REST interface or the console instead.

## REST interface

| request | answer |
|---|---|
| `GET /api/stats` | size of the collection, stream position, last snapshot |
| `GET /api/search?q=&mode=fused\|graph\|bm25&limit=&offset=` | ranked items, near-duplicates folded into their original |
| `GET /api/suggest?q=` | known terms for a prefix |
| `GET /api/items/<id>`, `GET /api/items/<id>/graph` | an item with its keyword points, links, reposts and storage; the item as a graph |
| `POST /api/items` | collect an item: `{"source", "name", "type", "title", "body", "tags", "url", "published"}` |
| `DELETE /api/items/<id>` | delete an item |
| `GET /api/topics`, `GET /api/topics/<label>` | keyword communities with the hot rule; the items of one community |
| `GET /api/sources` | sources with their template terms |
| `GET /api/maintenance`, `POST /api/maintenance/audit` | the refresh per day; agreement of the keyword sets with a recomputation |

The server listens on 127.0.0.1 and has no authentication. It refuses requests that name another host (against DNS rebinding) and writes that come from other web pages (a browser's POST must carry JSON and the console's own origin), but do not expose it to a network as it is. Writes go through the item stream, so the graph engine stays the only writer of the graph.

## How the code follows the paper

| Paper | Code |
|---|---|
| Eqs. (1)–(6): field-weighted, sublinear, source-aware TF-IDF and keyword points | `KPGraph.vectors`, `idf`, `bfac`, `score`, `topk` in [`kpgraph/engine.py`](kpgraph/engine.py); Listing 1 in [`kpgraph/listings.py`](kpgraph/listings.py) |
| Eq. (7): associations of keyword points | `KPGraph.assoc_rows`, with the sparse counts of [`kpgraph/cooc.py`](kpgraph/cooc.py) |
| Eqs. (8)–(9): relation of two items, insertion and linking | `KPGraph.expand`, `candidates`, `make_links`, `insert`; Listing 2 |
| Eqs. (10)–(11): drift-triggered lazy refresh with the boundary test | `KPGraph.end_of_day`, `affected`, `recheck`; Listing 3 |
| Eq. (12): duplicate merging | `KPGraph.check_dup`, `filtered_body`; bodies stored as references in [`collector/storage.py`](collector/storage.py) |
| Eqs. (13)–(14): keyword communities and placement | `KPGraph.lpa`, `assoc_graph`, and the end of `insert` |
| Eqs. (15)–(16): graph search, BM25 and their fusion | `KPGraph.graph_search`; `FullText.search` and `rrf` in [`kpgraph/fulltext.py`](kpgraph/fulltext.py) |
| Section 5.7: topic view, hot rule, deletion, retention | `KPGraph.communities`, `delete`; `GraphService.topics`, `retire_candidates` in [`collector/service.py`](collector/service.py) |
| Algorithm 1 | `insert` for every item and `end_of_day` for every day, driven by `GraphService._apply` (the system) or [`experiments/replay.py`](experiments/replay.py) (the experiments) |
| Section 6.1: collection, processing, graph, storage and service layers | [`collector/sources/`](collector/sources/), [`processing.py`](collector/processing.py) and [`segment.py`](collector/segment.py), [`service.py`](collector/service.py), [`storage.py`](collector/storage.py), [`api.py`](collector/api.py) and [`web/`](collector/web/) |
| Section 6.2: six tables, consistency, snapshots and replay | [`storage.py`](collector/storage.py), [`stream.py`](collector/stream.py), `GraphService.snapshot` and `_load` |

The parameters and their defaults are those of the paper ([`kpgraph/config.py`](kpgraph/config.py)). The engine keeps everything in memory: statistics, keyword postings, sparse co-occurrence counts and links. Terms, sources and items are added as they appear. Each batch of changes is written to the database in one transaction, together with the position in the stream that it reflects. A snapshot is taken every night (during a fast replay at most every 10 minutes). After a restart the service loads the snapshot and replays the stream after it, which reproduces the same graph because every step is deterministic given the arrival order and the seed. A test stops a service after its snapshot and restarts it, and checks that the graph and every row of the six tables come out the same.

## What differs from the system in the paper

The paper's deployment runs on three servers. This example runs on one computer with nothing to install beyond Python packages:

- The item stream is an SQLite log (`stream.db`) instead of a Redis stream, and the graph is stored in SQLite (`graph.db`) instead of PostgreSQL. A list partition per community becomes an item table clustered by (partition, slot), so that the items of a community lie together in their insertion order. Raw pages and files are kept in a folder (`objects/`) instead of MinIO.
- The REST interface uses the standard library's HTTP server instead of FastAPI, and the console is plain HTML and JavaScript instead of Vue 3 and ECharts. The graph engine and the REST interface share one process.
- Label propagation runs on each of the first seven days of a collection and then on every seventh day. This is the schedule of the replays, not a fixed weekday as in the deployed system.
- Single Chinese characters outside the dictionary are dropped during segmentation, and PDF files are not imported.

## Reproducing Section 7

```
python -m experiments.run_seed 104                       # the reported stream: about 4 minutes
python -m experiments.compare                            # results/ against experiments/paper_results/
python -m experiments.tables experiments/paper_results   # the paper's tables from its result files
python -m experiments.tables                             # the same tables from your results/
python -m experiments.run_all                            # all 69 runs: 15 streams, ablations, sweeps
python -m experiments.timing 104                         # timings; run it with no other load
python -m experiments.template_words 104                 # template words left, by source type
```

`run_seed` replays a generated stream through the engine and evaluates it: keyword quality against the reference keywords, related items, search, repost detection and storage placement, with the baselines of the paper. Each run writes `results/<tag>_s<seed>.json`. `run_all` runs the 15 streams of seeds 101–115, then the ablations of Table 8 and the parameter sweeps of Fig. 8 on seeds 101–103, about 45 minutes with 10 processes. Runs whose file exists are skipped, so an interrupted batch continues where it stopped.

On the development computer, the reported stream (seed 104) and the six ablations of seed 101 were run with this code. `compare` found every value identical to the paper's result files, except the timings, which depend on the computer. The graph built by the collection system from a full replay of stream 104 is also identical, item by item, to the one the experiments build. The keyword sets and weights, links, duplicates, partitions, community labels and refresh statistics were all compared. The timings in the paper come from [`paper_results/timing_s104.json`](experiments/paper_results/timing_s104.json), measured on the development computer (AMD Ryzen 5 3600, 64 GB of memory) with no other load; yours will differ.

## Tests

```
python -m unittest discover tests -v
```

The 39 tests take about three and a half minutes. They check:

- **Listings** (`test_listings.py`). Listing 1 gives the engine's keyword points and weights. The exception is items whose 10th and 11th scores tie exactly: the listing breaks such ties by the word, the engine by the term number. Given the engine's keyword points, Listing 2 stores exactly the engine's links, and Listing 3 selects the same items for re-examination as the engine.
- **Method** (`test_engine.py`). The equations on small hand-made cases: TF-IDF, source factor, NPMI and reciprocal rank fusion. On a generated stream: limits on links, precision of the duplicate check, the advantage of the refresh over keyword sets kept from insertion, communities and search. Deleting items leaves exactly the counts of the remaining items, and a repost deleted earlier is never made the original. A pickled engine continues as if it had not been interrupted, also when links use associations and the snapshot falls in the middle of a day, and searching during the day leaves the links unchanged.
- **System** (`test_system.py`). A replay through the stream and the service builds the same graph as the experiments. The six tables hold what the engine holds. A restart from a snapshot gives the same graph and rows. Deletion promotes a repost to original, and retirement moves items to cold storage with their full text. A replay interrupted while it is appended leaves the stream empty, and writers in several threads append a URL only once. The REST interface answers every request and refuses posts from other web pages and requests for other host names.
- **Connectors** (`test_connectors.py`). On the sample website: templates, pages with omitted end tags, feeds, the JSON interface, file import including Word documents, robots.txt read with the collector's User-Agent, URLs collected only once, `max_pages` over several runs, both segmenters, and the whole pipeline into the graph, including the repost of the notice.

## Sizes and times

Measured on the development computer:

| | items | building the graph | stream.db | graph.db | snapshot |
|---|---|---|---|---|---|
| `demo` (120 days) | 19,399 | 46 s | 30 MB | 126 MB | 46 MB |
| full replay (546 days) | 95,691 | 304 s | 149 MB | 630 MB | 220 MB |

Generating the stream adds about a minute in both cases. Building the graph includes processing every item and writing it to the database, so it takes longer than the 0.29 s per day of the engine alone in the paper. The database is large because it keeps the full text of every original and the postings of the full-text index (8.3 million rows for the full replay).
