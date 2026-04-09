"""Test suite for OK Runtime."""

import pytest
import json
import os
from pathlib import Path

from ok.config import OKConfig
from ok.expert_cache import LRUCache, ExpertCacheEntry
from ok.prefetch import ExpertPredictor, PrefetchScheduler


class TestOKConfig:
    """Test configuration management."""

    def test_default_config(self):
        """Test default config creation."""
        config = OKConfig()
        assert config.cache_size == 64
        assert config.prefetch_depth == 8
        assert config.num_threads == 4

    def test_ram_preset_4gb(self):
        """Test 4GB RAM preset."""
        config = OKConfig.for_ram(4)
        assert config.memory_limit_mb == 3500
        assert config.precision == "int4"
        assert config.num_threads == 2
        assert config.cache_size == 32

    def test_ram_preset_8gb(self):
        """Test 8GB RAM preset."""
        config = OKConfig.for_ram(8)
        assert config.memory_limit_mb == 6500
        assert config.precision == "int8"
        assert config.num_threads == 4
        assert config.cache_size == 64

    def test_ram_preset_16gb(self):
        """Test 16GB RAM preset."""
        config = OKConfig.for_ram(16)
        assert config.memory_limit_mb == 12000
        assert config.precision == "fp16"
        assert config.num_threads == 6
        assert config.cache_size == 128

    def test_save_load_config(self, tmp_path):
        """Test saving and loading config from JSON."""
        config = OKConfig(cache_size=128, num_threads=8)
        path = str(tmp_path / "config.json")
        config.save(path)

        loaded = OKConfig.load(path)
        assert loaded.cache_size == 128
        assert loaded.num_threads == 8

    def test_clone_config(self):
        """Test cloning config with overrides."""
        config = OKConfig()
        cloned = config.clone(cache_size=256)
        assert cloned.cache_size == 256
        assert cloned.num_threads == config.num_threads  # Unchanged


class TestLRUCache:
    """Test LRU expert cache."""

    def test_basic_put_get(self):
        """Test basic put and get operations."""
        cache = LRUCache(max_size=10)
        import numpy as np
        data = np.array([1.0, 2.0, 3.0], dtype=np.float16)

        cache.put(layer=0, expert_id=0, data=data, size_bytes=data.nbytes)
        entry = cache.get(layer=0, expert_id=0)

        assert entry is not None
        assert entry.layer == 0
        assert entry.expert_id == 0
        assert np.array_equal(entry.data, data)

    def test_cache_miss(self):
        """Test cache miss returns None."""
        cache = LRUCache(max_size=10)
        assert cache.get(layer=0, expert_id=99) is None

    def test_lru_eviction(self):
        """Test LRU eviction when cache is full."""
        cache = LRUCache(max_size=2)
        import numpy as np

        cache.put(0, 0, np.array([1.0]), 8)
        cache.put(0, 1, np.array([2.0]), 8)
        cache.put(0, 2, np.array([3.0]), 8)  # Should evict (0,0)

        assert cache.get(0, 0) is None  # Evicted
        assert cache.get(0, 1) is not None
        assert cache.get(0, 2) is not None
        assert cache.evictions == 1

    def test_hit_rate(self):
        """Test hit rate calculation."""
        cache = LRUCache(max_size=10)
        import numpy as np

        cache.put(0, 0, np.array([1.0]), 8)
        cache.get(0, 0)  # Hit
        cache.get(0, 1)  # Miss

        assert cache.hits == 1
        assert cache.misses == 1
        assert cache.hit_rate == 0.5

    def test_clear(self):
        """Test cache clearing."""
        cache = LRUCache(max_size=10)
        import numpy as np

        cache.put(0, 0, np.array([1.0]), 8)
        cache.put(0, 1, np.array([2.0]), 8)
        cache.clear()

        assert cache.size == 0
        assert cache.memory_bytes == 0

    def test_contains(self):
        """Test contains check."""
        cache = LRUCache(max_size=10)
        import numpy as np

        cache.put(0, 0, np.array([1.0]), 8)
        assert cache.contains(0, 0)
        assert not cache.contains(0, 1)

    def test_invalidate(self):
        """Test invalidating specific entry."""
        cache = LRUCache(max_size=10)
        import numpy as np

        cache.put(0, 0, np.array([1.0]), 8)
        assert cache.invalidate(0, 0)
        assert not cache.invalidate(0, 1)  # Doesn't exist
        assert cache.get(0, 0) is None  # Was removed


class TestExpertPredictor:
    """Test expert prediction."""

    def test_record_and_predict(self):
        """Test basic prediction after recording history."""
        predictor = ExpertPredictor(num_layers=2, num_experts_per_layer=4)

        # Record some history
        predictor.record([(0, 0), (0, 1), (1, 2)])
        predictor.record([(0, 0), (0, 2), (1, 2)])
        predictor.record([(0, 0), (0, 1), (1, 2)])

        # Predict next
        prediction = predictor.predict([(0, 0), (0, 1), (1, 2)])
        assert len(prediction) > 0

    def test_empty_history(self):
        """Test prediction with empty history returns current."""
        predictor = ExpertPredictor(num_layers=2, num_experts_per_layer=4)
        current = [(0, 0), (0, 1)]
        prediction = predictor.predict(current)
        assert prediction == current  # Returns current when no history


class TestPrefetchScheduler:
    """Test prefetch scheduling."""

    def test_scheduler_creation(self):
        """Test scheduler creates with correct defaults."""
        config = OKConfig()
        scheduler = PrefetchScheduler(config, num_layers=60, num_experts_per_layer=512)
        assert scheduler.total_prefetches == 0
        assert scheduler.useful_prefetches == 0

    def test_should_prefetch(self):
        """Test prefetch throttling."""
        config = OKConfig()
        scheduler = PrefetchScheduler(config, num_layers=2, num_experts_per_layer=4)

        # Should be able to prefetch initially
        assert scheduler.should_prefetch()

    def test_stats(self):
        """Test stats reporting."""
        config = OKConfig()
        scheduler = PrefetchScheduler(config, num_layers=2, num_experts_per_layer=4)
        stats = scheduler.stats

        assert "total_prefetches" in stats
        assert "prefetch_hit_rate" in stats
        assert "token_bucket" in stats


class TestModelInfo:
    """Test model info and detection."""

    def test_config_defaults(self):
        """Test all config defaults are set."""
        config = OKConfig()
        assert config.model_path == ""
        assert config.cache_dir != ""
        assert config.memory_limit_mb == -1
        assert config.stream_chunk_mb == 64
        assert config.cache_size == 64
        assert config.prefetch_depth == 8
        assert config.num_threads == 4
        assert config.batch_size == 1
        assert config.verbose is False
        assert config.device == "auto"
        assert config.precision == "auto"
        assert config.temperature == 0.7
        assert config.top_p == 0.9
        assert config.top_k == 40
        assert config.max_context == 4096


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
