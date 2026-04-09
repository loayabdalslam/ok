"""OK Runtime — Lightweight local inference for 1B/7B/16B models on constrained laptops.

Inspired by:
- flash-moe (danveloper): SSD streaming + Metal compute
- Apple's "LLM in a Flash": Predictive I/O + windowed weight loading
- Karpathy's autoresearch: Automated experimentation framework
- mlx-flash (matt-k-wong): MLX weight streaming + MPC prefetch
"""

__version__ = "0.1.0"
__all__ = [
    "OKRuntime",
    "OKConfig",
    "ModelLoader",
    "ExpertCache",
    "PrefetchScheduler",
    "InferenceEngine",
    "ExperimentRunner",
]

from ok.config import OKConfig
from ok.model_loader import ModelLoader
from ok.expert_cache import ExpertCache
from ok.prefetch import PrefetchScheduler
from ok.inference_engine import InferenceEngine
from ok.runtime import OKRuntime
from ok.experiments import ExperimentRunner
