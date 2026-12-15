"""Generator of calibrated replay streams with labels known by construction (Section 7.1 of the paper)."""
from .generator import Corpus, generate, N_DAYS, N_SUBS, N_TOPICS
from . import vocab

__all__ = ["Corpus", "generate", "vocab", "N_DAYS", "N_SUBS", "N_TOPICS"]
