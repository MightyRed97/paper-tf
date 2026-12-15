"""Settings of a collection: its data folder, the engine parameters and the source configuration.

A collection lives in one folder (data/ by default):
    collection.json   engine parameters, seed and options, written by `init`
    stream.db         the item stream
    graph.db          the six tables of the graph
    cold.db           items moved to cold storage
    snapshot.pkl      the engine state at the last snapshot
    objects/          raw pages and imported files
"""
import json
import os
from dataclasses import asdict, dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "config")


@dataclass
class Config:
    data: str = "data"
    params: dict = field(default_factory=dict)       # overrides of kpgraph.DEFAULT
    seed: int = 0                                     # seed of label propagation
    sources_file: str = ""                            # source configuration (JSON)
    userdict: str = os.path.join(CONFIG, "userdict.txt")
    stopwords: str = os.path.join(CONFIG, "stopwords.txt")
    use_jieba: bool = True
    batch_items: int = 500                            # stream entries per database transaction
    snapshot_days: int = 1                            # days between snapshots (1 = nightly)
    snapshot_minutes: float = 10.0                    # ... and at least this long, so a fast replay
                                                      # does not write one per simulated day
    tz_hours: int = 8                                 # days begin at 00:00 in UTC+8 (China Standard Time)

    def path(self, name):
        return os.path.join(self.data, name)

    @property
    def stream_db(self):
        return self.path("stream.db")

    @property
    def graph_db(self):
        return self.path("graph.db")

    @property
    def cold_db(self):
        return self.path("cold.db")

    @property
    def snapshot_file(self):
        return self.path("snapshot.pkl")

    @property
    def objects_dir(self):
        return self.path("objects")

    def save(self):
        os.makedirs(self.data, exist_ok=True)
        d = asdict(self)
        d.pop("data")
        with open(self.path("collection.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, data="data", **over):
        p = os.path.join(data, "collection.json")
        d = {}
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        d.update({k: v for k, v in over.items() if v is not None})
        return cls(data=data, **d)

    def sources(self):
        """Source configuration: key -> settings (name, type, connector, template, ...)."""
        return load_sources(self.sources_file)


def load_sources(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    return {s["key"]: s for s in cfg.get("sources", [])}
