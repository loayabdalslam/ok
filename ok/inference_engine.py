"""Inference Engine with Memory Management.

Combines:
- SSD-streamed expert weights (flash-moe approach)
- Compute backend abstraction (Metal / CPU / CUDA)
- Memory pressure management with swap file fallback
- LRU expert cache integration
- Prefetch scheduling

Architecture for old laptops (4GB/8GB/16GB):
- 4GB:  int4 precision, 2 threads, 32 expert cache, minimal prefetch
- 8GB:  int8 precision, 4 threads, 64 expert cache, moderate prefetch
- 16GB: fp16 precision, 6 threads, 128 expert cache, aggressive prefetch
"""

import os
import time
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

from ok.config import OKConfig
from ok.model_loader import ModelLoader
from ok.expert_cache import LRUCache
from ok.prefetch import PrefetchScheduler

logger = logging.getLogger(__name__)


class ComputeBackend:
    """Abstract compute backend (Metal / CPU / CUDA)."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._initialized = False

    def initialize(self) -> bool:
        raise NotImplementedError

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def rms_norm(self, x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """RMS Normalization (used in most modern LLMs)."""
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
        return (x / rms) * weight

    def swiglu(self, x: np.ndarray) -> np.ndarray:
        """SwiGLU activation: x * sigmoid(x) for half the dimensions."""
        dim = x.shape[-1] // 2
        gate, up = x[..., :dim], x[..., dim:]
        return gate * (1.0 / (1.0 + np.exp(-gate))) * up

    def rope(
        self,
        q: np.ndarray,
        k: np.ndarray,
        position: int,
        dim: int,
        base: float = 10000.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rotary Position Embedding."""
        inv_freq = 1.0 / (base ** (np.arange(0, dim, 2) / dim))
        freqs = np.einsum("i,j->ij", np.arange(position + 1), inv_freq)
        emb = np.concatenate([freqs, freqs], axis=-1)

        # Apply to q and k
        cos, sin = np.cos(emb), np.sin(emb)
        q_out = q * cos[position] + self._rotate_half(q) * sin[position]
        k_out = k * cos[position] + self._rotate_half(k) * sin[position]
        return q_out, k_out

    @staticmethod
    def _rotate_half(x: np.ndarray) -> np.ndarray:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return np.concatenate([-x2, x1], axis=-1)


class CPUBackend(ComputeBackend):
    """CPU compute backend using NumPy/BLAS."""

    def __init__(self, num_threads: int = 4):
        super().__init__("cpu")
        self.num_threads = num_threads

    def initialize(self) -> bool:
        try:
            # Set thread count for BLAS operations
            import os
            os.environ["OMP_NUM_THREADS"] = str(self.num_threads)
            os.environ["MKL_NUM_THREADS"] = str(self.num_threads)
            os.environ["OPENBLAS_NUM_THREADS"] = str(self.num_threads)
            self._initialized = True
            logger.info(f"CPU backend initialized with {self.num_threads} threads")
            return True
        except Exception as e:
            logger.error(f"CPU backend initialization failed: {e}")
            return False

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b


class MetalBackend(ComputeBackend):
    """Apple Metal compute backend (macOS only).

    Falls back to CPU on non-macOS platforms.
    """

    def __init__(self):
        super().__init__("metal")
        self._mlx_available = False

    def initialize(self) -> bool:
        if os.name != "posix" or not os.uname().sysname == "Darwin":
            logger.warning("Metal backend only available on macOS. Falling back to CPU.")
            self.device = "cpu"
            return False

        try:
            import mlx.core as mx
            self._mlx_available = True
            self._mx = mx
            logger.info("Metal backend initialized via MLX")
            self._initialized = True
            return True
        except ImportError:
            logger.warning("MLX not installed. Falling back to CPU.")
            self.device = "cpu"
            return False

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self._mlx_available:
            a_mlx = self._mx.array(a)
            b_mlx = self._mx.array(b)
            return np.array(self._mx.matmul(a_mlx, b_mlx))
        return a @ b


class CUDABackend(ComputeBackend):
    """CUDA compute backend (NVIDIA GPU)."""

    def __init__(self, device_id: int = 0):
        super().__init__("cuda")
        self.device_id = device_id

    def initialize(self) -> bool:
        try:
            import cupy as cp
            self._cp = cp
            cp.cuda.Device(self.device_id).use()
            self._initialized = True
            logger.info(f"CUDA backend initialized on device {self.device_id}")
            return True
        except ImportError:
            logger.warning("CuPy not available. Falling back to CPU.")
            self.device = "cpu"
            return False

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if hasattr(self, "_cp"):
            a_cp = self._cp.asarray(a)
            b_cp = self._cp.asarray(b)
            return self._cp.asnumpy(a_cp @ b_cp)
        return a @ b


class MemoryManager:
    """
    Manages memory pressure and swap file for old laptops.

    Features:
    - Tracks active memory usage
    - Creates/uses swap file when RAM is exhausted
    - Evicts least recently used experts under pressure
    """

    def __init__(self, config: OKConfig):
        self.config = config
        self._swap_fd = None
        self._swap_used = 0
        self._peak_memory = 0

    def initialize(self) -> bool:
        """Initialize swap file if configured."""
        if self.config.swap_size_mb <= 0:
            return True

        swap_path = Path(self.config.swap_path)
        swap_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Create sparse swap file
            self._swap_fd = os.open(
                str(swap_path),
                os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0),
            )
            # Set size
            os.ftruncate(self._swap_fd, self.config.swap_size_mb * 1024 * 1024)
            logger.info(
                f"Swap file created: {swap_path} "
                f"({self.config.swap_size_mb}MB)"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to create swap file: {e}")
            return False

    def write_to_swap(self, data: bytes, offset: int = 0) -> bool:
        """Write data to swap file."""
        if self._swap_fd is None:
            return False
        try:
            os.lseek(self._swap_fd, offset, os.SEEK_SET)
            os.write(self._swap_fd, data)
            self._swap_used = max(self._swap_used, offset + len(data))
            return True
        except Exception as e:
            logger.error(f"Swap write failed: {e}")
            return False

    def read_from_swap(self, size: int, offset: int = 0) -> Optional[bytes]:
        """Read data from swap file."""
        if self._swap_fd is None:
            return None
        try:
            os.lseek(self._swap_fd, offset, os.SEEK_SET)
            return os.read(self._swap_fd, size)
        except Exception as e:
            logger.error(f"Swap read failed: {e}")
            return None

    def close(self):
        """Close and optionally remove swap file."""
        if self._swap_fd:
            os.close(self._swap_fd)
            self._swap_fd = None

    @property
    def swap_used_mb(self) -> float:
        return self._swap_used / (1024 * 1024)

    @property
    def memory_stats(self) -> Dict[str, Any]:
        try:
            import psutil
            mem = psutil.virtual_memory()
            return {
                "total_mb": mem.total / (1024 * 1024),
                "available_mb": mem.available / (1024 * 1024),
                "used_percent": mem.percent,
                "swap_used_mb": self.swap_used_mb,
            }
        except ImportError:
            return {
                "swap_used_mb": self.swap_used_mb,
            }


class GenerationStats:
    """Tracks statistics during text generation."""

    def __init__(self):
        self.tokens_generated = 0
        self.total_time = 0.0
        self.prompt_eval_time = 0.0
        self.token_times: List[float] = []
        self.cache_hits = 0
        self.cache_misses = 0
        self.experts_loaded = 0
        self.peak_memory_mb = 0.0

    @property
    def tokens_per_second(self) -> float:
        if self.total_time == 0:
            return 0.0
        return self.tokens_generated / self.total_time

    @property
    def avg_time_per_token(self) -> float:
        if not self.token_times:
            return 0.0
        return sum(self.token_times) / len(self.token_times)

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tokens_generated": self.tokens_generated,
            "total_time_sec": round(self.total_time, 3),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "avg_ms_per_token": round(self.avg_time_per_token * 1000, 2),
            "cache_hit_rate": round(self.cache_hit_rate, 3),
            "experts_loaded": self.experts_loaded,
            "peak_memory_mb": round(self.peak_memory_mb, 1),
        }


class InferenceEngine:
    """
    Core inference engine for old laptops.

    Architecture (synthesizing flash-moe + Apple LLM in a Flash + mlx-flash):

    1. Non-expert weights: mmap'd, stay in RAM (~5GB)
    2. Expert weights: streamed from SSD on-demand
    3. Expert cache: LRU cache for recently used experts
    4. Prefetch: predict and load next layer's experts during compute
    5. Compute: Metal/CPU/CUDA backend
    6. Memory manager: swap file fallback for RAM exhaustion

    Token generation loop:
    for each token:
        1. Determine active experts (routing)
        2. Check cache -> load from SSD if miss
        3. Prefetch next layer's experts
        4. Run forward pass through experts
        5. Combine outputs, sample next token
        6. Record expert usage for prediction
    """

    def __init__(self, config: OKConfig):
        self.config = config
        self.model_loader: Optional[ModelLoader] = None
        self.expert_cache = LRUCache(
            max_size=config.cache_size,
            max_memory_bytes=config.memory_limit_mb * 1024 * 1024 // 2,
        )
        self.prefetch_scheduler: Optional[PrefetchScheduler] = None
        self.memory_manager = MemoryManager(config)
        self.compute_backend: Optional[ComputeBackend] = None

        # State
        self._kv_cache: Optional[np.ndarray] = None
        self._position = 0
        self._lock = threading.Lock()

    def initialize(self, model_loader: ModelLoader) -> bool:
        """
        Initialize the inference engine with a loaded model.

        Returns True if successful.
        """
        self.model_loader = model_loader

        # Initialize compute backend
        device = self.config.device
        if device == "auto":
            # Try Metal first (macOS), then CUDA, then CPU
            self.compute_backend = MetalBackend()
            if not self.compute_backend.initialize():
                self.compute_backend = CUDABackend()
                if not self.compute_backend.initialize():
                    self.compute_backend = CPUBackend(self.config.num_threads)
                    self.compute_backend.initialize()
        elif device == "metal":
            self.compute_backend = MetalBackend()
            self.compute_backend.initialize()
        elif device == "cuda":
            self.compute_backend = CUDABackend()
            self.compute_backend.initialize()
        else:
            self.compute_backend = CPUBackend(self.config.num_threads)
            self.compute_backend.initialize()

        logger.info(f"Compute backend: {self.compute_backend.device}")

        # Initialize memory manager
        self.memory_manager.initialize()

        # Initialize prefetch scheduler (assume 60 layers, 512 experts for Qwen397B)
        # Actual values would come from model metadata
        num_layers = self.model_loader.model_info.get("num_layers", 60)
        num_experts = self.model_loader.model_info.get("num_experts", 512)
        self.prefetch_scheduler = PrefetchScheduler(
            self.config, num_layers, num_experts
        )

        logger.info("Inference engine initialized")
        return True

    def generate(
        self,
        prompt_tokens: List[int],
        max_tokens: int = 128,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
    ) -> Generator[int, None, None]:
        """
        Generate tokens autoregressively.

        Yields token IDs one at a time.
        """
        stats = GenerationStats()
        temperature = temperature or self.config.temperature
        top_p = top_p or self.config.top_p
        top_k = top_k or self.config.top_k

        # Initialize KV cache for context
        self._init_kv_cache(len(prompt_tokens) + max_tokens)

        start_time = time.monotonic()

        # Process prompt (can be batched for efficiency)
        logger.info(f"Processing prompt: {len(prompt_tokens)} tokens")
        prompt_start = time.monotonic()

        # For streaming: process prompt tokens but only yield generated ones
        for i, token_id in enumerate(prompt_tokens[:-1]):
            self._forward_pass(token_id, position=i)

        self._position = len(prompt_tokens) - 1
        stats.prompt_eval_time = time.monotonic() - prompt_start

        # Generate new tokens
        current_token = prompt_tokens[-1] if prompt_tokens else 0

        try:
            for _ in range(max_tokens):
                token_start = time.monotonic()

                # Forward pass
                logits = self._forward_pass(current_token, position=self._position)

                # Sample
                next_token = self._sample(logits, temperature, top_p, top_k)

                self._position += 1
                stats.tokens_generated += 1

                token_time = time.monotonic() - token_start
                stats.token_times.append(token_time)

                # Record expert usage for prefetch prediction
                if self.prefetch_scheduler:
                    # (Simplified: would track actual expert usage)
                    self.prefetch_scheduler.record_actual_experts([])

                yield next_token

                # Stop if EOS token
                if next_token == 2:  # Common EOS token
                    break

                current_token = next_token

        finally:
            stats.total_time = time.monotonic() - start_time
            stats.peak_memory_mb = max(
                stats.peak_memory_mb,
                self.memory_manager.memory_stats.get("available_mb", 0),
            )
            logger.info(f"Generation stats: {stats.to_dict()}")

    def _forward_pass(self, token_id: int, position: int) -> np.ndarray:
        """
        Single token forward pass.

        Returns logits for next token prediction.
        """
        # Get embedding
        embedding = self._get_embedding(token_id)

        # Run through transformer layers
        hidden = embedding
        for layer_idx in range(self._get_num_layers()):
            hidden = self._run_layer(hidden, layer_idx, position)

        # Final RMS norm
        norm_weight = self.model_loader.get_non_expert("output.weight")
        if norm_weight is not None:
            hidden = self.compute_backend.rms_norm(hidden, norm_weight)

        # Output projection
        output_weight = self.model_loader.get_non_expert("lm_head.weight")
        if output_weight is not None:
            logits = self.compute_backend.matmul(hidden, output_weight.T)
        else:
            logits = hidden

        return logits

    def _run_layer(
        self, hidden: np.ndarray, layer_idx: int, position: int
    ) -> np.ndarray:
        """Run a single transformer layer with expert streaming."""
        # 1. Attention (uses non-expert weights)
        hidden = self._run_attention(hidden, layer_idx, position)

        # 2. MoE experts (stream from SSD)
        hidden = self._run_moe(hidden, layer_idx)

        return hidden

    def _run_attention(
        self, hidden: np.ndarray, layer_idx: int, position: int
    ) -> np.ndarray:
        """Run attention mechanism (non-expert weights)."""
        # Simplified attention - would use actual model weights
        q_weight = self.model_loader.get_non_expert(
            f"layers.{layer_idx}.attention.q_proj.weight"
        )
        if q_weight is None:
            # Fallback: pass through
            return hidden

        q = self.compute_backend.matmul(hidden, q_weight.T)
        return hidden  # Simplified

    def _run_moe(self, hidden: np.ndarray, layer_idx: int) -> np.ndarray:
        """
        Run Mixture of Experts for a layer.

        Core logic from flash-moe:
        1. Route to K active experts
        2. Check cache -> load from SSD if miss
        3. Run expert forward passes
        4. Combine with routing weights
        """
        # Simplified routing (would use actual gate network)
        num_experts = self.config.active_experts_per_layer
        active_experts = []

        for expert_id in range(num_experts):
            key = (layer_idx, expert_id)

            # Check cache first
            cached = self.expert_cache.get(layer_idx, expert_id)
            if cached is not None:
                expert_weight = cached.data
                self._stats_cache_hits(1)
            else:
                # Load from SSD
                self._stats_cache_misses(1)
                experts = self.model_loader.get_experts([key])
                if key in experts:
                    expert_weight = experts[key]
                    # Add to cache
                    self.expert_cache.put(
                        layer_idx, expert_id, expert_weight, expert_weight.nbytes
                    )
                    self.experts_loaded += 1
                else:
                    continue

            active_experts.append((key, expert_weight))

        # Run experts and combine
        if not active_experts:
            return hidden

        # Simplified combine (equal weights)
        output = sum(
            self.compute_backend.matmul(hidden, w.T)
            for _, w in active_experts
        ) / len(active_experts)

        return output + hidden  # Residual connection

    def _get_embedding(self, token_id: int) -> np.ndarray:
        """Get token embedding."""
        # Would use actual embedding table
        embed_dim = self.config.max_context
        return np.random.randn(1, embed_dim).astype(np.float16)

    def _sample(
        self,
        logits: np.ndarray,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> int:
        """Sample next token from logits."""
        # Apply temperature
        if temperature > 0:
            logits = logits / temperature

        # Top-k filtering
        if top_k > 0:
            indices = np.argsort(logits[0])[-top_k:]
            mask = np.ones_like(logits, dtype=bool)
            mask[0, indices] = False
            logits[0][mask] = -float("inf")

        # Top-p (nucleus) filtering
        if top_p < 1.0:
            probs = self.compute_backend.softmax(logits[0])
            sorted_idx = np.argsort(probs)[::-1]
            cumulative = np.cumsum(probs[sorted_idx])
            cutoff = cumulative > top_p
            if np.any(cutoff):
                logits[0][sorted_idx[cutoff]] = -float("inf")

        # Sample
        probs = self.compute_backend.softmax(logits[0])
        return int(np.random.choice(len(probs), p=probs))

    def _init_kv_cache(self, max_length: int):
        """Initialize KV cache."""
        # Simplified - would allocate actual KV cache
        self._kv_cache = {}
        self._position = 0

    def _get_num_layers(self) -> int:
        return self.model_loader.model_info.get("num_layers", 60)

    def _stats_cache_hits(self, n: int = 1):
        pass  # Would update stats

    def _stats_cache_misses(self, n: int = 1):
        pass  # Would update stats

    @property
    def experts_loaded(self) -> int:
        return self.expert_cache.misses

    def reset(self):
        """Reset generation state."""
        self._kv_cache = None
        self._position = 0
        self.expert_cache.clear()
        if self.prefetch_scheduler:
            self.prefetch_scheduler.cancel_pending_prefetches()

    def shutdown(self):
        """Release all resources."""
        self.reset()
        self.memory_manager.close()
        if self.model_loader:
            self.model_loader.close()
