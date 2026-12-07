"""Multi-query retrieval helpers: query expansion + result fusion.

Used by ``SearchEngine.retrieve_context`` to gather broad, de-duplicated
context for an agent harness in a single call.
"""

from .expand import expand_queries
from .fuse import RRF_K, fuse
from .reranker import CrossEncoderReranker

__all__ = ["CrossEncoderReranker", "expand_queries", "fuse", "RRF_K"]
