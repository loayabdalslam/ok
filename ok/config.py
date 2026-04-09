"""Configuration management for OK Runtime."""

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class OKConfig:
    """
    OK Runtime configuration.

    Parameters tuned for old laptops (4GB / 8GB / 16GB RAM):

    Attributes:
        model_path:       Path to the model file (.gguf, .safetensors, etc.)
        cache_dir:        Directory for cached weights / checkpoints
        memory_limit_mb:  Max RAM to use (auto-detected if -1)
        stream_chunk_mb:  Size of SSD read chunks in MB
        cache_size:       Number of expert slots in LRU cache
        prefetch_depth:   How many tokens ahead to prefetch experts
        num_threads:      CPU threads for compute
        batch_size:       Tokens per batch (1 for streaming)
        verbose:          Enable debug output
        device:           Compute device: 'cpu', 'metal', 'cuda', 'auto'
        precision:        Weight precision: 'fp16', 'int8', 'int4', 'auto'
        temperature:      Sampling temperature
        top_p:            Nucleus sampling threshold
        top_k:            Top-k sampling limit
        max_context:      Max context window size
        gpu_memory_mb:    Max GPU VRAM to use (0 = auto-detect)
        swap_path:        SSD swap file path (for overflow memory)
        swap_size_mb:     Max swap size in MB
        model_format:     Model format hint: 'gguf', 'safetensors', 'auto'
        tokenizer_path:   Path to tokenizer (auto if not set)
        log_file:         Log file path (None = no file logging)
    """

    model_path: str = ""
    cache_dir: str = str(Path.home() / ".ok" / "cache")
    memory_limit_mb: int = -1  # auto-detect
    stream_chunk_mb: int = 64
    cache_size: int = 64
    prefetch_depth: int = 8
    num_threads: int = 4
    batch_size: int = 1
    verbose: bool = False
    device: str = "auto"
    precision: str = "auto"
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    max_context: int = 4096
    gpu_memory_mb: int = 0  # auto
    swap_path: str = ""
    swap_size_mb: int = 2048
    model_format: str = "auto"
    tokenizer_path: str = ""
    log_file: Optional[str] = None

    # MoE-specific settings
    num_experts: int = -1
    num_experts_per_tok: int = -1
    active_experts_per_layer: int = 8

    # Profiling
    profile: bool = False
    profile_output: str = "ok_profile.json"

    @classmethod
    def for_ram(cls, ram_gb: int) -> "OKConfig":
        """Create a preset config based on available RAM."""
        if ram_gb <= 4:
            return cls(
                memory_limit_mb=3500,
                stream_chunk_mb=32,
                cache_size=32,
                prefetch_depth=4,
                num_threads=2,
                precision="int4",
                max_context=2048,
            )
        elif ram_gb <= 8:
            return cls(
                memory_limit_mb=6500,
                stream_chunk_mb=64,
                cache_size=64,
                prefetch_depth=8,
                num_threads=4,
                precision="int8",
                max_context=4096,
            )
        elif ram_gb <= 16:
            return cls(
                memory_limit_mb=12000,
                stream_chunk_mb=128,
                cache_size=128,
                prefetch_depth=12,
                num_threads=6,
                precision="fp16",
                max_context=8192,
            )
        else:
            return cls(
                memory_limit_mb=ram_gb * 1024 - 2048,
                stream_chunk_mb=256,
                cache_size=256,
                prefetch_depth=16,
                num_threads=8,
                precision="fp16",
                max_context=16384,
            )

    def save(self, path: str) -> None:
        """Save config to JSON file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "OKConfig":
        """Load config from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def clone(self, **overrides) -> "OKConfig":
        """Return a copy with optional overrides."""
        d = asdict(self)
        d.update(overrides)
        return OKConfig(**d)

    def __post_init__(self):
        if not self.swap_path:
            self.swap_path = str(Path(self.cache_dir) / "ok_swap.dat")
