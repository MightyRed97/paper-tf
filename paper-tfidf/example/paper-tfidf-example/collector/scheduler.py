"""The scheduler of the collection layer: starts each connector at the interval set for its source
(interval_minutes in the source configuration) and, at 01:00, closes the previous day if no item of
the new day has closed it yet, so that the nightly refresh runs on quiet days too."""
import datetime as dt
import threading
import time

from .sources import CONNECTORS, Fetcher
from .sources.connectors import collect


class Scheduler(threading.Thread):
    def __init__(self, sources, stream, objects, tz_hours=8, log=print):
        super().__init__(daemon=True)
        self.sources = {k: v for k, v in sources.items() if v.get("connector") in CONNECTORS}
        self.stream, self.objects, self.log = stream, objects, log
        self.tz = dt.timezone(dt.timedelta(hours=tz_hours))
        self.next = {k: 0.0 for k in self.sources}
        self.closed = None
        self.fetcher = Fetcher()
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            now = time.time()
            for key, cfg in self.sources.items():
                if now >= self.next[key]:
                    collect({key: cfg}, self.stream, self.objects, log=self.log, fetcher=self.fetcher)
                    self.next[key] = time.time() + 60.0 * float(cfg.get("interval_minutes", 60))
            local = dt.datetime.fromtimestamp(now, self.tz)
            yesterday = (local.date() - dt.timedelta(days=1)).isoformat()
            if local.hour >= 1 and self.closed != yesterday:
                self.stream.append("close_day", {"date": yesterday})
                self.closed = yesterday
            self.stop.wait(5)
