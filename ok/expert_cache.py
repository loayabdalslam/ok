"""LRU Expert Cache for MoE models.

Implements an LRU (Least Recently Used) cache for expert weights,
following the approach from Apple's "LLM in a Flash" paper.

Key idea: only load the experts needed for the current token into RAM.
Non-expert weights stay pinned. A prediction system anticipates which
experts will be needed and pre-fetches them just-in-time.
"""

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple
import threading
import time
import logging

logger = logging.getLogger(__name__)


class ExpertCacheEntry:
    """Single cached expert with its data and metadata."""

    __slots__ = ("data", "layer", "expert_id", "last_used", "size_bytes")

    def __init__(self, data: Any, layer: int, expert_id: int, size_bytes: int):
        self.data = data
        self.layer = layer
        self.expert_id = expert_id
        self.last_used = time.monotonic()
        self.size_bytes = size_bytes


class LRUCache:
    """Thread-safe LRU cache for expert weights."""

    def __init__(self, max_size: int, max_memory_bytes: int = 0):
        """
        Args:
            max_size: Max number of entries (0 = unlimited)
            max_memory_bytes: Max total memory in bytes (0 = unlimited)
        """
        self._cache: OrderedDict[str, ExpertCacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._max_size = max_size
        self._max_memory = max_memory_bytes
        self._current_memory = 0

        # Statistics
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.prefetches = 0

    def _make_key(self, layer: int, expert_id: int) -> str:
        return f"L{layer}:E{expert_id}"

    def get(self, layer: int, expert_id: int) -> Optional[ExpertCacheEntry]:
        """Get an expert from the cache. Returns None if not cached."""
        key = self._make_key(layer, expert_id)
        with self._lock:
            if key in self._cache:
                entry = self._cache.pop(key)
                entry.last_used = time.monotonic()
                self._cache[key] = entry
                self.hits += 1
                return entry
            self.misses += 1
            return None

    def put(self, layer: int, expert_id: int, data: Any, size_bytes: int) -> None:
        """Store an expert in the cache, evicting LRU entries if needed."""
        key = self._make_key(layer, expert_id)
        with self._lock:
            # Remove existing entry if present
            if key in self._cache:
                old = self._cache.pop(key)
                self._current_memory -= old.size_bytes

            # Evict LRU entries to make room
            while self._should_evict(size_bytes):
                if not self._cache:
                    break
                evict_key, evict_entry = self._cache.popitem(last=False)
                self._current_memory -= evict_entry.size_bytes
                self.evictions += 1

            entry = ExpertCacheEntry(data, layer, expert_id, size_bytes)
            self._cache[key] = entry
            self._current_memory += size_bytes

    def _should_evict(self, incoming_bytes: int) -> bool:
        if self._max_size and len(self._cache) >= self._max_size:
            return True
        if self._max_memory and self._current_memory + incoming_bytes > self._max_memory:
            return True
        return False

    def contains(self, layer: int, expert_id: int) -> bool:
        """Check if an expert is cached without updating LRU order."""
        key = self._make_key(layer, expert_id)
        return key in self._cache

    def invalidate(self, layer: int, expert_id: int) -> bool:
        """Remove a specific expert from the cache."""
        key = self._make_key(layer, expert_id)
        with self._lock:
            if key in self._cache:
                entry = self._cache.pop(key)
                self._current_memory -= entry.size_bytes
                return True
            return False

    def clear(self) -> None:
        """Clear the entire cache."""
        with self._lock:
            self._cache.clear()
            self._current_memory = 0
            self.hits = 0
            self.misses = 0
            self.evictions = 0

    @property
    def size(self) -> int:
        return len(self._cache)

    @property
    def memory_bytes(self) -> int:
        return self._current_memory

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def stats(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "memory_bytes": self.memory_bytes,
            "memory_mb": self.memory_bytes / (1024 * 1024),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "evictions": self.evictions,
            "prefetches": self.prefetches,
            "max_size": self._max_size,
        }

    def get_all_layers(self) -> List[int]:
        """Return sorted list of all cached layer IDs."""
        with self._lock:
            return sorted(set(e.layer for e in self._cache.values()))

    def get_experts_for_layer(self, layer: int) -> List[int]:
        """Return list of cached expert IDs for a given layer."""
        with self._lock:
            return [e.expert_id for e in self._cache.values() if e.layer == layer]
