"""OK Runtime — Main entry point for model inference.

Usage:
    from ok import OKRuntime, OKConfig

    # Simple usage
    runtime = OKRuntime()
    runtime.load("path/to/model.gguf")
    for token in runtime.generate("Hello, how are you?"):
        print(token, end="", flush=True)

    # Configured for 8GB laptop
    config = OKConfig.for_ram(8)
    runtime = OKRuntime(config)
"""

import logging
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from ok.config import OKConfig
from ok.model_loader import ModelLoader
from ok.inference_engine import InferenceEngine

logger = logging.getLogger(__name__)


class OKRuntime:
    """
    OK Runtime — main interface for local LLM inference on old laptops.

    Combines:
    - SSD streaming (flash-moe): stream model weights from disk on-demand
    - Expert caching (Apple LLM in a Flash): LRU cache for MoE experts
    - Predictive prefetch (mlx-flash): overlap I/O with compute
    - Memory management: swap file fallback for RAM exhaustion
    - Multi-backend compute: Metal / CUDA / CPU

    Designed for:
    - 4GB RAM:  int4 quantization, 2 threads, minimal cache
    - 8GB RAM:  int8 quantization, 4 threads, moderate cache
    - 16GB RAM: fp16 quantization, 6 threads, full cache
    """

    def __init__(self, config: Optional[OKConfig] = None):
        """
        Initialize OK Runtime.

        Args:
            config: Configuration object. Auto-detects RAM if not provided.
        """
        if config is None:
            # Auto-detect RAM and create appropriate config
            config = self._detect_ram_config()

        self.config = config
        self.model_loader = ModelLoader(config)
        self.engine = InferenceEngine(config)
        self._tokenizer = None
        self._loaded = False

        # Setup logging
        if config.verbose:
            logging.basicConfig(level=logging.DEBUG)
        elif config.log_file:
            logging.basicConfig(
                level=logging.INFO,
                filename=config.log_file,
                filemode="w",
            )
        else:
            logging.basicConfig(level=logging.WARNING)

    def load(self, model_path: str) -> bool:
        """
        Load a model for inference.

        Args:
            model_path: Path to model file (.gguf, .safetensors, etc.)

        Returns:
            True if successful
        """
        logger.info(f"Loading model: {model_path}")

        if not self.model_loader.load(model_path):
            logger.error(f"Failed to load model: {model_path}")
            return False

        if not self.engine.initialize(self.model_loader):
            logger.error("Failed to initialize inference engine")
            return False

        # Load tokenizer
        self._load_tokenizer(model_path)

        self._loaded = True
        logger.info("Model loaded successfully")
        return True

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
    ) -> Generator[str, None, None]:
        """
        Generate text from a prompt.

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0-1.0)
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling limit

        Yields:
            Generated text tokens
        """
        if not self._loaded:
            raise RuntimeError("No model loaded. Call load() first.")

        # Tokenize prompt
        prompt_tokens = self.tokenize(prompt)

        # Generate tokens
        for token_id in self.engine.generate(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        ):
            # Detokenize
            text = self.detokenize([token_id])
            yield text

    def generate_tokens(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
    ) -> Generator[int, None, None]:
        """Generate token IDs directly."""
        if not self._loaded:
            raise RuntimeError("No model loaded. Call load() first.")

        prompt_tokens = self.tokenize(prompt)

        yield from self.engine.generate(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = None,
    ) -> str:
        """
        Chat completion with message history.

        Args:
            messages: List of {role, content} dicts
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated response text
        """
        # Format as chat prompt
        prompt = self._format_chat(messages)
        response = ""
        for token in self.generate(prompt, max_tokens, temperature):
            response += token
        return response

    def tokenize(self, text: str) -> List[int]:
        """Tokenize text to token IDs."""
        if self._tokenizer:
            return self._tokenizer.encode(text)
        # Fallback: simple whitespace tokenization
        return [hash(word) % 32000 for word in text.split()]

    def detokenize(self, tokens: List[int]) -> str:
        """Detokenize token IDs to text."""
        if self._tokenizer:
            return self._tokenizer.decode(tokens)
        # Fallback
        return " ".join(f"[{t}]" for t in tokens)

    def get_stats(self) -> Dict[str, Any]:
        """Get runtime statistics."""
        stats = {
            "loaded": self._loaded,
            "config": {
                "memory_limit_mb": self.config.memory_limit_mb,
                "precision": self.config.precision,
                "device": self.config.device,
                "cache_size": self.config.cache_size,
            },
            "model": self.model_loader.model_info,
        }

        if self._loaded:
            stats["model_loader"] = self.model_loader.stats
            stats["engine"] = {
                "experts_loaded": self.engine.experts_loaded,
                "cache_stats": self.engine.expert_cache.stats(),
            }
            if self.engine.prefetch_scheduler:
                stats["prefetch"] = self.engine.prefetch_scheduler.stats

        return stats

    def reset(self):
        """Reset generation state."""
        if self.engine:
            self.engine.reset()

    def close(self):
        """Release all resources."""
        if self.engine:
            self.engine.shutdown()
        self._loaded = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()

    # --- Private Methods ---

    def _detect_ram_config(self) -> OKConfig:
        """Auto-detect RAM and create appropriate config."""
        try:
            import psutil
            ram_gb = psutil.virtual_memory().total // (1024**3)
            logger.info(f"Detected {ram_gb}GB RAM")
            return OKConfig.for_ram(ram_gb)
        except ImportError:
            logger.warning("psutil not available, using default config")
            return OKConfig.for_ram(8)  # Default to 8GB config

    def _load_tokenizer(self, model_path: str):
        """Load tokenizer for the model."""
        # Try to find tokenizer files near the model
        path = Path(model_path)
        tokenizer_path = self.config.tokenizer_path or str(
            path.parent / "tokenizer.model"
        )

        if Path(tokenizer_path).exists():
            try:
                from sentencepiece import SentencePieceProcessor
                self._tokenizer = SentencePieceProcessor()
                self._tokenizer.load(tokenizer_path)
                logger.info(f"Loaded tokenizer: {tokenizer_path}")
            except Exception as e:
                logger.warning(f"Failed to load tokenizer: {e}")
        else:
            logger.warning("No tokenizer found, using fallback")

    def _format_chat(self, messages: List[Dict[str, str]]) -> str:
        """Format chat messages into prompt."""
        formatted = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                formatted += f"<|system|>\n{content}\n"
            elif role == "user":
                formatted += f"<|user|>\n{content}\n"
            elif role == "assistant":
                formatted += f"<|assistant|>\n{content}\n"
        formatted += "<|assistant|>\n"
        return formatted
