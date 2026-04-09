"""Automated Experiment Framework — inspired by Karpathy's autoresearch.

Key principles from autoresearch:
1. Fixed time budget per experiment (5 min wall clock)
2. Only modify one file (keeps search space manageable)
3. Evaluate after each run (val_bpb or custom metric)
4. Accept improvements, discard regressions
5. Maintain research log
6. Iterate autonomously overnight

For OK Runtime:
- Experiments test different config combinations
- Metrics: tokens/sec, memory usage, cache hit rate
- Auto-generates optimal config for specific hardware
"""

import json
import time
import logging
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ok.config import OKConfig
from ok.runtime import OKRuntime

logger = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    """Result of a single experiment."""

    experiment_id: int
    config: Dict[str, Any]
    metrics: Dict[str, float]
    success: bool
    error: Optional[str] = None
    duration_sec: float = 0.0

    @property
    def score(self) -> float:
        """Composite score for ranking experiments."""
        if not self.success:
            return 0.0
        # Weighted combination of metrics
        return (
            self.metrics.get("tokens_per_second", 0) * 0.4
            + self.metrics.get("cache_hit_rate", 0) * 0.3
            + (1.0 - self.metrics.get("memory_percent", 1.0)) * 0.2
            + self.metrics.get("prefetch_hit_rate", 0) * 0.1
        )


class ExperimentRunner:
    """
    Automated experimentation framework for OK Runtime.

    Usage:
        runner = ExperimentRunner(model_path="model.gguf")

        # Run overnight experiments
        runner.run_experiments(
            param_grid={
                "precision": ["int4", "int8", "fp16"],
                "cache_size": [32, 64, 128],
                "prefetch_depth": [4, 8, 12],
            },
            max_experiments=100,
            time_budget_sec=300,  # 5 min per experiment
        )

        # Get best config
        best = runner.get_best_config()
        best.save("optimal_config.json")
    """

    def __init__(
        self,
        model_path: str,
        base_config: Optional[OKConfig] = None,
        results_dir: str = "ok_experiments",
    ):
        """
        Args:
            model_path: Path to model file for testing
            base_config: Base configuration to vary
            results_dir: Directory to store experiment results
        """
        self.model_path = model_path
        self.base_config = base_config or OKConfig()
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self._results: List[ExperimentResult] = []
        self._experiment_id = 0
        self._log_file = self.results_dir / "experiment_log.jsonl"

    def run_experiments(
        self,
        param_grid: Optional[Dict[str, List[Any]]] = None,
        max_experiments: int = 100,
        time_budget_sec: float = 300.0,
        eval_fn: Optional[Callable[[ExperimentResult], bool]] = None,
        accept_threshold: float = 0.0,
    ) -> List[ExperimentResult]:
        """
        Run automated experiments.

        Args:
            param_grid: Dict of param names to values to test
            max_experiments: Maximum number of experiments to run
            time_budget_sec: Time budget per experiment (seconds)
            eval_fn: Custom evaluation function (returns True if accepted)
            accept_threshold: Minimum score to accept experiment

        Returns:
            List of accepted experiment results
        """
        if param_grid is None:
            param_grid = self._default_param_grid()

        # Generate experiment configs
        configs = self._grid_to_configs(param_grid)
        configs = configs[:max_experiments]

        logger.info(
            f"Starting {len(configs)} experiments "
            f"(time budget: {time_budget_sec}s each)"
        )

        accepted = []
        for i, config_dict in enumerate(configs):
            logger.info(f"Experiment {i+1}/{len(configs)}: {config_dict}")

            start_time = time.monotonic()
            self._experiment_id += 1

            try:
                # Create config
                config = self._dict_to_config(config_dict)

                # Run experiment
                metrics = self._run_single_experiment(
                    config, time_budget_sec
                )

                result = ExperimentResult(
                    experiment_id=self._experiment_id,
                    config=config_dict,
                    metrics=metrics,
                    success=True,
                    duration_sec=time.monotonic() - start_time,
                )

                # Evaluate
                score = result.score
                passed = score >= accept_threshold
                if eval_fn is not None:
                    passed = passed and eval_fn(result)

                if passed:
                    accepted.append(result)
                    logger.info(
                        f"  ACCEPTED (score={score:.3f}, "
                        f"tok/s={metrics.get('tokens_per_second', 0):.2f})"
                    )
                else:
                    logger.info(
                        f"  REJECTED (score={score:.3f})"
                    )

            except Exception as e:
                result = ExperimentResult(
                    experiment_id=self._experiment_id,
                    config=config_dict,
                    metrics={},
                    success=False,
                    error=str(e),
                    duration_sec=time.monotonic() - start_time,
                )
                logger.error(f"  FAILED: {e}")
                traceback.print_exc()

            self._results.append(result)
            self._log_result(result)

        logger.info(
            f"Experiments complete: "
            f"{len(accepted)}/{len(self._results)} accepted"
        )

        return accepted

    def run_single_experiment(
        self, config: OKConfig, time_budget_sec: float = 300.0
    ) -> Dict[str, float]:
        """
        Run a single experiment and return metrics.

        Args:
            config: Configuration to test
            time_budget_sec: Maximum time to run

        Returns:
            Dict of metrics
        """
        metrics = {
            "tokens_per_second": 0.0,
            "cache_hit_rate": 0.0,
            "prefetch_hit_rate": 0.0,
            "memory_percent": 1.0,
            "total_tokens": 0,
            "error_rate": 0.0,
        }

        try:
            # Load model
            runtime = OKRuntime(config)
            if not runtime.load(self.model_path):
                raise RuntimeError("Failed to load model")

            start_time = time.monotonic()
            total_tokens = 0
            errors = 0

            # Generate test text
            prompt = "The quick brown fox"
            max_time = time_budget_sec

            for token in runtime.generate(prompt, max_tokens=256):
                if time.monotonic() - start_time > max_time:
                    break
                total_tokens += 1

            elapsed = time.monotonic() - start_time

            # Collect metrics
            stats = runtime.get_stats()
            metrics["tokens_per_second"] = total_tokens / max(elapsed, 0.001)
            metrics["total_tokens"] = total_tokens

            if "engine" in stats and "cache_stats" in stats["engine"]:
                metrics["cache_hit_rate"] = stats["engine"]["cache_stats"].get(
                    "hit_rate", 0.0
                )

            if "prefetch" in stats:
                metrics["prefetch_hit_rate"] = stats["prefetch"].get(
                    "prefetch_hit_rate", 0.0
                )

            metrics["memory_percent"] = stats.get("config", {}).get(
                "memory_limit_mb", 0
            ) / (config.memory_limit_mb or 8192)

            runtime.close()

        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            metrics["error"] = str(e)
            metrics["error_rate"] = 1.0

        return metrics

    def get_best_config(self) -> Optional[OKConfig]:
        """Get the configuration of the best experiment."""
        accepted = [r for r in self._results if r.success and r.score > 0]
        if not accepted:
            return None

        best = max(accepted, key=lambda r: r.score)
        return self._dict_to_config(best.config)

    def get_results(self) -> List[ExperimentResult]:
        """Get all experiment results."""
        return self._results.copy()

    def save_results(self, path: Optional[str] = None):
        """Save all results to JSON file."""
        path = path or str(self.results_dir / "results.json")
        data = [asdict(r) for r in self._results]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Results saved to {path}")

    def load_results(self, path: Optional[str] = None):
        """Load results from JSON file."""
        path = path or str(self.results_dir / "results.json")
        with open(path) as f:
            data = json.load(f)
        self._results = [ExperimentResult(**d) for d in data]
        logger.info(f"Loaded {len(self._results)} results from {path}")

    def plot_results(self, path: Optional[str] = None):
        """Generate a plot of experiment results (if matplotlib available)."""
        try:
            import matplotlib.pyplot as plt

            results = [r for r in self._results if r.success]
            if not results:
                logger.warning("No successful results to plot")
                return

            fig, axes = plt.subplots(2, 2, figsize=(12, 8))

            # Tokens/sec
            axes[0, 0].bar(
                range(len(results)),
                [r.metrics.get("tokens_per_second", 0) for r in results],
            )
            axes[0, 0].set_title("Tokens per Second")
            axes[0, 0].set_xlabel("Experiment")
            axes[0, 0].set_ylabel("tok/s")

            # Cache hit rate
            axes[0, 1].bar(
                range(len(results)),
                [r.metrics.get("cache_hit_rate", 0) for r in results],
            )
            axes[0, 1].set_title("Cache Hit Rate")
            axes[0, 1].set_xlabel("Experiment")
            axes[0, 1].set_ylabel("Hit Rate")

            # Score over time
            axes[1, 0].plot(
                [r.score for r in results],
                marker="o",
            )
            axes[1, 0].set_title("Experiment Score")
            axes[1, 0].set_xlabel("Experiment")
            axes[1, 0].set_ylabel("Score")

            # Memory usage
            axes[1, 1].bar(
                range(len(results)),
                [r.metrics.get("memory_percent", 0) for r in results],
            )
            axes[1, 1].set_title("Memory Usage")
            axes[1, 1].set_xlabel("Experiment")
            axes[1, 1].set_ylabel("Memory %")

            plt.tight_layout()

            path = path or str(self.results_dir / "results_plot.png")
            plt.savefig(path, dpi=150)
            logger.info(f"Plot saved to {path}")

        except ImportError:
            logger.warning("matplotlib not available, cannot plot results")

    # --- Private Methods ---

    def _default_param_grid(self) -> Dict[str, List[Any]]:
        """Default parameter grid for experimentation."""
        return {
            "precision": ["int4", "int8", "fp16"],
            "cache_size": [32, 64, 128, 256],
            "prefetch_depth": [4, 8, 12, 16],
            "num_threads": [2, 4, 6, 8],
            "stream_chunk_mb": [32, 64, 128],
            "batch_size": [1, 2, 4],
        }

    def _grid_to_configs(
        self, param_grid: Dict[str, List[Any]]
    ) -> List[Dict[str, Any]]:
        """Convert parameter grid to list of configs (cartesian product)."""
        import itertools

        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combos = list(itertools.product(*values))

        return [dict(zip(keys, combo)) for combo in combos]

    def _dict_to_config(self, d: Dict[str, Any]) -> OKConfig:
        """Convert dict to OKConfig, using base_config for missing values."""
        config_dict = {
            k: getattr(self.base_config, k)
            for k in OKConfig.__dataclass_fields__
        }
        config_dict.update(d)
        return OKConfig(**config_dict)

    def _run_single_experiment(
        self, config: OKConfig, time_budget_sec: float
    ) -> Dict[str, float]:
        """Run a single experiment and return metrics."""
        return self.run_single_experiment(config, time_budget_sec)

    def _log_result(self, result: ExperimentResult):
        """Append result to JSONL log file."""
        with open(self._log_file, "a") as f:
            json.dump(asdict(result), f)
            f.write("\n")
