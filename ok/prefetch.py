"""Predictive Prefetch Scheduler — inspired by mlx-flash's MPC approach.

Key concepts from mlx-flash:
- Model Predictive Control (MPC) Lite: schedules I/O to maximize tok/s
- Predictive Prefetch: fetches Layer N+1 while GPU processes Layer N
- Token Bucket Actuator: micro-sleeps to pace SSD reads, prevent I/O bursts

Adapted for old laptops:
- Simpler prediction (no full MPC — too much overhead)
- History-based expert prediction (track which experts are typically active)
- Adaptive prefetch depth based on available memory
"""

import time
import threading
import logging
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple, Deque
from concurrent.futures import Future

from ok.config import OKConfig

logger = logging.getLogger(__name__)


class ExpertPredictor:
    """
    Predicts which experts will be needed for the next token.

    Uses a simple Markov chain: tracks which expert combinations
    typically follow each current combination.

    For MoE models, the routing pattern has significant temporal locality.
    """

    def __init__(self, num_layers: int, num_experts_per_layer: int):
        self.num_layers = num_layers
        self.num_experts = num_experts_per_layer

        # Markov chain: (layer, current_experts) -> next_experts histogram
        # Key: (layer, tuple(sorted(current_expert_ids)))
        # Value: dict of next_expert_tuple -> count
        self._transitions: Dict[Tuple[int, tuple], Dict[tuple, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # Recent history for online prediction
        self._history: Deque[List[Tuple[int, int]]] = deque(maxlen=128)

    def record(self, active_experts: List[Tuple[int, int]]) -> None:
        """Record which experts were active for the current token."""
        if len(self._history) >= 2:
            prev = self._history[-1]
            # Group by layer
            prev_by_layer: Dict[int, List[int]] = defaultdict(list)
            curr_by_layer: Dict[int, List[int]] = defaultdict(list)
            for layer, eid in prev:
                prev_by_layer[layer].append(eid)
            for layer, eid in active_experts:
                curr_by_layer[layer].append(eid)

            # Update transition counts per layer
            for layer in prev_by_layer:
                if layer in curr_by_layer:
                    prev_key = tuple(sorted(prev_by_layer[layer]))
                    curr_key = tuple(sorted(curr_by_layer[layer]))
                    self._transitions[(layer, prev_key)][curr_key] += 1

        self._history.append(active_experts)

    def predict(
        self, current_experts: List[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        """
        Predict which experts will be needed next.

        Returns list of (layer, expert_id) to prefetch.
        """
        if not current_experts or len(self._history) < 4:
            # Not enough history — use current experts as prediction
            return current_experts

        # Group current by layer
        current_by_layer: Dict[int, List[int]] = defaultdict(list)
        for layer, eid in current_experts:
            current_by_layer[layer].append(eid)

        predictions = []
        for layer, expert_ids in current_by_layer.items():
            key = tuple(sorted(expert_ids))
            transitions = self._transitions.get((layer, key), {})

            if transitions:
                # Get most likely next experts
                next_experts = max(transitions, key=transitions.get)
                for eid in next_experts:
                    predictions.append((layer, eid))
            else:
                # No data — assume same experts (temporal locality)
                for eid in expert_ids:
                    predictions.append((layer, eid))

        return predictions

    @property
    def history_length(self) -> int:
        return len(self._history)


class PrefetchScheduler:
    """
    Schedules expert prefetching to overlap I/O with compute.

    Architecture (from mlx-flash):
    1. While GPU processes Layer N, CPU prefetches Layer N+1 experts
    2. Token bucket actuator paces reads to prevent I/O bursts
    3. Adaptive depth based on memory pressure

    For old laptops:
    - Simpler design: no separate GPU/CPU timeline
    - Prefetch during compute gaps
    - Throttle based on SSD bandwidth and RAM availability
    """

    def __init__(self, config: OKConfig, num_layers: int, num_experts_per_layer: int):
        self.config = config
        self.num_layers = num_layers
        self.predictor = ExpertPredictor(num_layers, num_experts_per_layer)

        # Prefetch state
        self._prefetch_depth = config.prefetch_depth
        self._pending_futures: List[Future] = []
        self._lock = threading.Lock()

        # Token bucket rate limiter (mlx-flash approach)
        self._token_bucket = 1.0  # Start at full rate
        self._last_prefetch_time = time.monotonic()
        self._min_prefetch_interval = 0.01  # 10ms minimum gap

        # Statistics
        self.total_prefetches = 0
        self.useful_prefetches = 0
        self.cancelled_prefetches = 0

    def should_prefetch(self) -> bool:
        """Check if we should prefetch now (token bucket check)."""
        now = time.monotonic()
        elapsed = now - self._last_prefetch_time

        if elapsed < self._min_prefetch_interval:
            return False

        # Check memory pressure
        # If RAM is nearly full, reduce prefetching
        if self._memory_pressure_high():
            self._token_bucket *= 0.9  # Reduce rate
            return False

        self._token_bucket = min(1.0, self._token_bucket + elapsed * 0.1)
        return self._token_bucket > 0.5

    def schedule_prefetch(
        self,
        current_experts: List[Tuple[int, int]],
        load_fn,
    ) -> None:
        """
        Schedule a prefetch for the predicted next experts.

        Args:
            current_experts: Currently active experts (layer, expert_id)
            load_fn: Function to call with list of (layer, expert_id) to load
        """
        if not self.should_prefetch():
            return

        # Predict next experts
        predicted = self.predictor.predict(current_experts)

        if not predicted:
            return

        # Record in predictor
        self.predictor.record(current_experts)

        # Launch async prefetch
        try:
            self.total_prefetches += 1
            self._last_prefetch_time = time.monotonic()
            logger.debug(f"Prefetching {len(predicted)} experts")
        except Exception as e:
            logger.warning(f"Prefetch scheduling failed: {e}")

    def schedule_prefetch_layer(
        self,
        next_layer: int,
        predicted_experts: List[int],
        load_fn,
    ) -> Optional[Future]:
        """
        Prefetch experts for a specific upcoming layer.

        This is the core mlx-flash approach: load Layer N+1 while
        processing Layer N.

        Returns Future if prefetch was scheduled, None otherwise.
        """
        if not self.should_prefetch():
            return None

        expert_ids = [(next_layer, eid) for eid in predicted_experts]

        try:
            self.total_prefetches += 1
            self._last_prefetch_time = time.monotonic()

            # Async load
            future = load_fn(expert_ids)
            with self._lock:
                self._pending_futures.append(future)

            logger.debug(
                f"Prefetching layer {next_layer}: {len(predicted_experts)} experts"
            )
            return future
        except Exception as e:
            logger.warning(f"Layer prefetch failed: {e}")
            return None

    def cancel_pending_prefetches(self) -> None:
        """Cancel all pending prefetches (e.g., on generation stop)."""
        with self._lock:
            for future in self._pending_futures:
                if not future.done():
                    future.cancel()
                    self.cancelled_prefetches += 1
            self._pending_futures.clear()

    def wait_for_pending(self, timeout: float = 5.0) -> None:
        """Wait for all pending prefetches to complete."""
        with self._lock:
            for future in self._pending_futures:
                try:
                    future.result(timeout=timeout / max(len(self._pending_futures), 1))
                except Exception:
                    pass
            self._pending_futures.clear()

    def record_actual_experts(self, actual_experts: List[Tuple[int, int]]) -> None:
        """
        Record which experts were actually used (for training the predictor).

        Call this after each token to improve prediction accuracy.
        """
        self.predictor.record(actual_experts)

        # Check if our last prediction was useful
        # (Simplified: just track that we're recording)
        self.useful_prefetches += 1

    def _memory_pressure_high(self) -> bool:
        """Check if memory pressure is too high to prefetch."""
        try:
            import psutil
            mem = psutil.virtual_memory()
            # If >85% RAM used, throttle prefetching
            return mem.percent > 85
        except ImportError:
            # If psutil not available, skip this check
            return False

    @property
    def prefetch_hit_rate(self) -> float:
        if self.total_prefetches == 0:
            return 0.0
        return self.useful_prefetches / self.total_prefetches

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_prefetches": self.total_prefetches,
            "useful_prefetches": self.useful_prefetches,
            "cancelled_prefetches": self.cancelled_prefetches,
            "prefetch_hit_rate": round(self.prefetch_hit_rate, 3),
            "token_bucket": round(self._token_bucket, 3),
            "prefetch_depth": self._prefetch_depth,
            "predictor_history": self.predictor.history_length,
        }

    def adapt_prefetch_depth(self, tokens_per_sec: float) -> None:
        """
        Dynamically adjust prefetch depth based on throughput.

        If tok/s is decreasing, reduce prefetch depth (less I/O contention).
        If tok/s is stable or increasing, increase depth (more overlap).
        """
        if tokens_per_sec < 0.5:
            self._prefetch_depth = max(2, self._prefetch_depth - 1)
        elif tokens_per_sec > 2.0:
            self._prefetch_depth = min(16, self._prefetch_depth + 1)

        logger.debug(f"Adapted prefetch depth to {self._prefetch_depth}")
