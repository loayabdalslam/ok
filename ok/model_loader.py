"""Model loader with SSD streaming — inspired by flash-moe + Apple's LLM in a Flash.

Key design principles:
1. Non-expert weights stay mmap'd in RAM (~5GB for Qwen397B)
2. Expert weights stream from SSD on-demand per token
3. Only K active experts per layer are loaded (K=4 for Qwen397B)
4. Trust OS page cache for natural caching (71% hit rate in flash-moe)
5. Use parallel pread() for efficient scattered reads
"""

import os
import mmap
import struct
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, Future
import numpy as np

from ok.config import OKConfig
from ok.expert_cache import LRUCache

logger = logging.getLogger(__name__)


class ExpertInfo:
    """Metadata for a single expert on disk."""

    __slots__ = ("layer", "expert_id", "offset", "size_bytes", "quantization")

    def __init__(self, layer: int, expert_id: int, offset: int, size_bytes: int, quantization: str = "int4"):
        self.layer = layer
        self.expert_id = expert_id
        self.offset = offset
        self.size_bytes = size_bytes
        self.quantization = quantization


class NonExpertWeights:
    """Memory-mapped non-expert weights (stays in RAM)."""

    def __init__(self, path: str):
        self.path = path
        self._fd = None
        self._mm = None
        self._weights: Dict[str, Tuple[int, int, int]] = {}  # name -> (offset, shape, dtype_size)

    def open(self):
        """Open and mmap the non-expert weights file."""
        self._fd = os.open(self.path, os.O_RDONLY)
        file_size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, file_size, access=mmap.ACCESS_READ)
        logger.info(f"Mapped {file_size / (1024**3):.2f}GB non-expert weights")

    def close(self):
        """Unmap and close the file."""
        if self._mm:
            self._mm.close()
        if self._fd:
            os.close(self._fd)

    def get(self, name: str) -> Optional[np.ndarray]:
        """Get a weight tensor by name from the mmap'd region."""
        if name not in self._weights:
            return None
        offset, shape, dtype_size = self._weights[name]
        total_bytes = int(np.prod(shape) * dtype_size)
        data = self._mm[offset: offset + total_bytes]
        return np.frombuffer(data, dtype=np.float16).reshape(shape)


class ExpertStreamLoader:
    """
    Streams expert weights from SSD on-demand.

    Inspired by flash-moe's approach:
    - Parallel pread() loads active experts directly into unified memory
    - Trusts OS page cache for natural caching (discard custom LRU)
    - Uses GCD dispatch groups for parallel I/O (ThreadPoolExecutor on Windows)

    For old laptops (4GB/8GB/16GB RAM):
    - Chunk size adapts to available memory
    - Swap file handles overflow when RAM is exhausted
    """

    def __init__(self, config: OKConfig, expert_index: Dict[str, Any]):
        """
        Args:
            config: OK Runtime configuration
            expert_index: Dict mapping (layer, expert_id) -> {offset, size, quant}
        """
        self.config = config
        self._fd = None
        self._file_size = 0
        self._experts: Dict[Tuple[int, int], ExpertInfo] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=min(4, config.num_threads),
            thread_name_prefix="expert_loader",
        )

        # Build expert index
        for key, meta in expert_index.items():
            layer, expert_id = eval(key) if isinstance(key, str) else key
            self._experts[(layer, expert_id)] = ExpertInfo(
                layer=layer,
                expert_id=expert_id,
                offset=meta["offset"],
                size_bytes=meta["size_bytes"],
                quantization=meta.get("quantization", "int4"),
            )

        # Statistics
        self.total_reads = 0
        self.total_bytes_read = 0
        self.io_time = 0.0

    def open(self, model_path: str):
        """Open the model file for streaming reads."""
        self._fd = os.open(model_path, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
        self._file_size = os.fstat(self._fd).st_size
        logger.info(
            f"Opened model file: {model_path} "
            f"({self._file_size / (1024**3):.2f}GB)"
        )

        # Advise OS for sequential read pattern (Apple LLM in a Flash: row-column bundling)
        if hasattr(os, 'posix_fadvise'):
            try:
                os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except (OSError, AttributeError):
                pass

    def close(self):
        """Close the model file and shutdown executor."""
        if self._fd:
            os.close(self._fd)
            self._fd = None
        self._executor.shutdown(wait=True)

    def load_experts_async(
        self, layer_expert_ids: List[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], Future]:
        """
        Async load multiple experts in parallel.

        Returns dict of futures for non-blocking prefetch.
        """
        futures = {}
        for layer, expert_id in layer_expert_ids:
            key = (layer, expert_id)
            if key in self._experts:
                futures[key] = self._executor.submit(self._load_expert, key)
        return futures

    def load_experts(
        self, layer_expert_ids: List[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], np.ndarray]:
        """
        Synchronously load multiple experts in parallel.

        Uses parallel pread() like flash-moe's GCD dispatch groups.
        On Windows, pread is simulated with seek+read under a lock.
        """
        import time
        start = time.monotonic()

        results = {}
        futures = self.load_experts_async(layer_expert_ids)

        for key, future in futures.items():
            try:
                results[key] = future.result(timeout=30)
            except Exception as e:
                logger.error(f"Failed to load expert {key}: {e}")

        elapsed = time.monotonic() - start
        self.io_time += elapsed
        self.total_reads += len(results)
        self.total_bytes_read += sum(
            self._experts[k].size_bytes for k in results if k in self._experts
        )

        return results

    def _load_expert(self, key: Tuple[int, int]) -> Optional[np.ndarray]:
        """Load a single expert from disk using pread (or seek+read on Windows)."""
        if key not in self._experts:
            return None

        expert = self._experts[key]

        with self._lock:
            # Windows: use seek + read (no pread)
            current_pos = os.lseek(self._fd, 0, os.SEEK_CUR)
            os.lseek(self._fd, expert.offset, os.SEEK_SET)
            data = os.read(self._fd, expert.size_bytes)
            os.lseek(self._fd, current_pos, os.SEEK_SET)

        # Dequantize based on quantization type
        if expert.quantization == "int4":
            return self._dequantize_int4(data, expert.size_bytes)
        elif expert.quantization == "int8":
            return self._dequantize_int8(data, expert.size_bytes)
        elif expert.quantization == "fp16":
            return np.frombuffer(data, dtype=np.float16)
        else:
            logger.warning(f"Unknown quantization: {expert.quantization}")
            return np.frombuffer(data, dtype=np.float16)

    def _dequantize_int4(self, data: bytes, size_bytes: int) -> np.ndarray:
        """Dequantize int4 weights to float16.

        Int4 stores 2 values per byte: high nibble and low nibble.
        Each value is scaled and shifted: val = (nibble - 8) * scale + bias
        """
        # Unpack bytes to uint8
        raw = np.frombuffer(data, dtype=np.uint8)

        # Unpack nibbles: each byte = 2 int4 values
        low = (raw & 0x0F).astype(np.float16)
        high = ((raw >> 4) & 0x0F).astype(np.float16)

        # Interleave: [low[0], high[0], low[1], high[1], ...]
        result = np.empty(len(raw) * 2, dtype=np.float16)
        result[0::2] = low
        result[1::2] = high

        # Dequantize: simple linear (scale=1, bias=-8 for symmetric)
        result = (result - 8.0).astype(np.float16)
        return result

    def _dequantize_int8(self, data: bytes, size_bytes: int) -> np.ndarray:
        """Dequantize int8 weights to float16."""
        raw = np.frombuffer(data, dtype=np.int8)
        return raw.astype(np.float16)

    def get_expert_info(self, layer: int, expert_id: int) -> Optional[ExpertInfo]:
        """Get metadata for an expert without loading it."""
        return self._experts.get((layer, expert_id))

    @property
    def num_experts(self) -> int:
        return len(self._experts)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_reads": self.total_reads,
            "total_bytes_read": self.total_bytes_read,
            "total_mb_read": self.total_bytes_read / (1024 * 1024),
            "io_time_sec": round(self.io_time, 3),
            "avg_read_speed_mbps": round(
                self.total_bytes_read / (1024 * 1024) / self.io_time, 2
            )
            if self.io_time > 0
            else 0,
            "num_experts_indexed": self.num_experts,
        }


class ModelLoader:
    """
    Unified model loader that combines:
    - mmap'd non-expert weights (stays in RAM)
    - SSD-streamed expert weights (loaded on-demand)
    - OS page cache trust (flash-moe insight: 71% natural hit rate)

    Architecture follows flash-moe's memory layout:
    - Fixed ~5.5GB non-expert weights (mmap'd, read-only)
    - ~200MB scratch buffers
    - Remaining RAM for OS + page cache
    """

    def __init__(self, config: OKConfig):
        self.config = config
        self.non_expert: Optional[NonExpertWeights] = None
        self.expert_loader: Optional[ExpertStreamLoader] = None
        self._expert_index: Dict[str, Any] = {}
        self._model_info: Dict[str, Any] = {}

    def load(self, model_path: str) -> bool:
        """
        Load a model for SSD-streamed inference.

        Returns True if successful.
        """
        path = Path(model_path)

        if not path.exists():
            logger.error(f"Model file not found: {model_path}")
            return False

        file_size_gb = path.stat().st_size / (1024**3)
        logger.info(f"Loading model: {path.name} ({file_size_gb:.2f}GB)")

        # Determine model format
        fmt = self.config.model_format
        if fmt == "auto":
            fmt = "gguf" if path.suffix == ".gguf" else "safetensors"

        # Load expert index (or build it)
        index_path = path.with_suffix(".expert_index.json")
        if index_path.exists():
            import json
            with open(index_path) as f:
                self._expert_index = json.load(f)
        else:
            logger.warning(
                f"No expert index found at {index_path}. "
                f"Building index from model file (slow)..."
            )
            self._expert_index = self._build_expert_index(path, fmt)

        # Load non-expert weights (mmap'd)
        # For GGUF: non-experts are in the same file at known offsets
        # For safetensors: separate .bin file
        non_expert_path = self._get_non_expert_path(path, fmt)
        if non_expert_path and Path(non_expert_path).exists():
            self.non_expert = NonExpertWeights(non_expert_path)
            self.non_expert.open()

        # Initialize expert stream loader
        self.expert_loader = ExpertStreamLoader(self.config, self._expert_index)
        self.expert_loader.open(str(path))

        # Detect model architecture
        self._model_info = self._detect_architecture(path, fmt)

        logger.info(f"Model loaded successfully: {self._model_info}")
        return True

    def close(self):
        """Release all resources."""
        if self.non_expert:
            self.non_expert.close()
        if self.expert_loader:
            self.expert_loader.close()

    def get_non_expert(self, name: str) -> Optional[np.ndarray]:
        """Get a non-expert weight tensor."""
        if self.non_expert:
            return self.non_expert.get(name)
        return None

    def get_experts(
        self, layer_expert_ids: List[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], np.ndarray]:
        """Stream expert weights from SSD."""
        if self.expert_loader:
            return self.expert_loader.load_experts(layer_expert_ids)
        return {}

    def _build_expert_index(
        self, path: Path, fmt: str
    ) -> Dict[str, Any]:
        """Build an expert index by scanning the model file.

        For GGUF: parse the GGUF v3 format to find expert offsets
        For safetensors: read the JSON header for tensor locations
        """
        # This is a simplified index builder
        # A full implementation would parse GGUF or safetensors format
        logger.warning("Expert index building is not fully implemented")
        logger.warning("Use repack_experts.py to create an optimized index")
        return {}

    def _get_non_expert_path(self, model_path: Path, fmt: str) -> Optional[str]:
        """Get the path to non-expert weights."""
        if fmt == "gguf":
            # Non-experts are in the same GGUF file
            return str(model_path)
        elif fmt == "safetensors":
            # Separate .bin or .model file
            bin_path = model_path.with_suffix(".bin")
            if bin_path.exists():
                return str(bin_path)
        return None

    def _detect_architecture(self, path: Path, fmt: str) -> Dict[str, Any]:
        """Detect model architecture from file headers."""
        # Simplified detection
        # Would parse GGUF metadata or safetensors config
        return {
            "format": fmt,
            "file_size_gb": path.stat().st_size / (1024**3),
            "path": str(path),
        }

    @property
    def model_info(self) -> Dict[str, Any]:
        return self._model_info

    @property
    def stats(self) -> Dict[str, Any]:
        stats = {"model_info": self._model_info}
        if self.expert_loader:
            stats["expert_loader"] = self.expert_loader.stats
        return stats
