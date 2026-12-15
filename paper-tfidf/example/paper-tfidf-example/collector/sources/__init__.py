"""The collection layer: connectors for websites, feeds, JSON interfaces and files, the replay of a
generated stream, and the scheduler that starts the connectors at intervals set per source."""
from .connectors import CONNECTORS, FeedConnector, FileImporter, JsonConnector, WebAdapter, collect, parse_feed
from .fetch import Fetcher

__all__ = ["CONNECTORS", "FeedConnector", "FileImporter", "JsonConnector", "WebAdapter", "collect", "parse_feed",
           "Fetcher"]
