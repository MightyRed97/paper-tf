"""HTTP fetching for the connectors: robots.txt, a delay between requests to the same host, a timeout
and a size limit. The User-Agent names the software only.

One Fetcher serves all sources of a collection run (and the scheduler keeps one for its lifetime), so the
delay holds per host even when several sources live on the same site."""
import time
import urllib.error
import urllib.request
import urllib.robotparser
from urllib.parse import urlparse

USER_AGENT = "kpgraph-collector/1.0"
ROBOTS_TTL = 3600.0                                   # seconds before robots.txt is read again


class Fetcher:
    def __init__(self, delay=1.0, timeout=20, max_bytes=5_000_000, robots=True, user_agent=USER_AGENT):
        self.delay, self.timeout, self.max_bytes = delay, timeout, max_bytes
        self.use_robots, self.ua = robots, user_agent
        self._last = {}
        self._robots = {}

    def _read_robots(self, base):
        """The rules of a site, read with our User-Agent and timeout. 401, 403 and server errors forbid
        everything for now; a missing robots.txt allows everything; an unreachable site gives None."""
        rp = urllib.robotparser.RobotFileParser(base + "/robots.txt")
        req = urllib.request.Request(base + "/robots.txt", headers={"User-Agent": self.ua})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                rp.parse(r.read(500_000).decode("utf-8", errors="replace").splitlines())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) or e.code >= 500:
                rp.disallow_all = True
            else:
                rp.allow_all = True
        except (urllib.error.URLError, OSError, ValueError):
            return None
        return rp

    def allowed(self, url):
        if not self.use_robots:
            return True
        u = urlparse(url)
        base = f"{u.scheme}://{u.netloc}"
        hit = self._robots.get(base)
        if hit is None or time.time() - hit[1] > ROBOTS_TTL:
            hit = (self._read_robots(base), time.time())
            self._robots[base] = hit
        rp = hit[0]
        return rp is None or rp.can_fetch(self.ua, url)

    def get(self, url, delay=None):
        """The body of a URL as bytes; raises PermissionError if robots.txt forbids it."""
        u = urlparse(url)
        if u.scheme not in ("http", "https"):
            raise ValueError(f"only http and https are fetched: {url}")
        if not self.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        wait = (self.delay if delay is None else delay) - (time.time() - self._last.get(u.netloc, 0))
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept": "*/*"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = r.read(self.max_bytes + 1)
        finally:
            self._last[u.netloc] = time.time()
        if len(data) > self.max_bytes:
            raise ValueError(f"{url} is larger than {self.max_bytes} bytes")
        return data
