"""Monitoring and Progress UI for OK Runtime.

Provides:
- Real-time progress bar during generation
- TUI (Text User Interface) with stats dashboard
- Rich terminal output with live metrics
"""

import time
import sys
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ProgressBar:
    """
    Simple progress bar for token generation.

    Shows:
    - Tokens generated / max tokens
    - Current speed (tok/s)
    - ETA
    """

    def __init__(self, max_tokens: int, width: int = 40):
        self.max_tokens = max_tokens
        self.width = width
        self.current = 0
        self.start_time = time.monotonic()
        self.last_update = 0

    def update(self, tokens_generated: int):
        """Update progress bar."""
        self.current = tokens_generated
        now = time.monotonic()

        if now - self.last_update < 0.1:  # Throttle updates
            return

        self.last_update = now
        elapsed = now - self.start_time
        speed = tokens_generated / max(elapsed, 0.001)
        eta = (self.max_tokens - tokens_generated) / max(speed, 0.001)

        progress = min(tokens_generated / max(self.max_tokens, 1), 1.0)
        filled = int(self.width * progress)
        bar = "█" * filled + "░" * (self.width - filled)

        sys.stdout.write(
            f"\r[{bar}] {tokens_generated}/{self.max_tokens} | "
            f"{speed:.2f} tok/s | ETA: {eta:.0f}s"
        )
        sys.stdout.flush()

    def done(self):
        """Complete the progress bar."""
        elapsed = time.monotonic() - self.start_time
        speed = self.current / max(elapsed, 0.001)
        sys.stdout.write(
            f"\nDone! {self.current} tokens in {elapsed:.2f}s "
            f"({speed:.2f} tok/s)\n"
        )
        sys.stdout.flush()


class StatsDashboard:
    """
    Live stats dashboard for OK Runtime.

    Displays:
    - Tokens/sec
    - Cache hit rate
    - Memory usage
    - Experts loaded
    - Prefetch efficiency
    """

    def __init__(self):
        self._stats = {}
        self._start_time = time.monotonic()

    def update(self, stats: Dict[str, Any]):
        """Update dashboard with new stats."""
        self._stats = stats
        self._render()

    def _render(self):
        """Render the dashboard."""
        # Clear screen and render stats
        # For now, just log — would use curses/rich for real TUI
        logger.debug(f"Stats: {self._stats}")


class RichProgress:
    """
    Rich-style progress display (if rich is available).

    Shows:
    - [model_name] generating...
    - Token count, speed, ETA
    - Live memory/cache stats
    """

    def __init__(self, model_name: str, max_tokens: int):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.current = 0
        self.start_time = time.monotonic()
        self._rich_available = False

        try:
            from rich.console import Console
            from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn
            from rich.live import Live

            self._console = Console()
            self._rich_available = True
        except ImportError:
            pass

    def start(self):
        """Start the progress display."""
        if self._rich_available:
            from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn, TaskProgressColumn

            self._progress = Progress(
                TextColumn(f"[bold blue]{self.model_name}"),
                BarColumn(),
                TaskProgressColumn(),
                TextColumn("[bold blue]•"),
                TextColumn("[progress.percentage]{task.percentage:.0f}%"),
                TextColumn("[bold blue]•"),
                TextColumn("[green]{task.fields[tok_s]} tok/s"),
                TimeRemainingColumn(),
                console=self._console,
            )
            self._task = self._progress.add_task(
                "generating", total=self.max_tokens, tok_s="0.00"
            )
            self._progress.start()

    def update(self, tokens_generated: int, tokens_per_sec: float = 0.0):
        """Update progress."""
        self.current = tokens_generated

        if self._rich_available and hasattr(self, '_progress'):
            self._progress.update(
                self._task,
                completed=tokens_generated,
                refresh=True,
                tok_s=f"{tokens_per_sec:.2f}",
            )

    def done(self):
        """Complete the progress display."""
        if self._rich_available and hasattr(self, '_progress'):
            self._progress.update(self._task, completed=self.max_tokens)
            self._progress.stop()
        else:
            elapsed = time.monotonic() - self.start_time
            speed = self.current / max(elapsed, 0.001)
            print(f"\nGenerated {self.current} tokens in {elapsed:.1f}s ({speed:.2f} tok/s)")


class GenerationMonitor:
    """
    Unified monitoring interface.

    Automatically uses Rich if available, falls back to simple progress bar.
    """

    def __init__(self, model_name: str, max_tokens: int, use_rich: bool = True):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.use_rich = use_rich

        if use_rich:
            self._monitor = RichProgress(model_name, max_tokens)
        else:
            self._monitor = ProgressBar(max_tokens)

    def start(self):
        """Start monitoring."""
        if hasattr(self._monitor, 'start'):
            self._monitor.start()

    def update(self, tokens_generated: int, tokens_per_sec: float = 0.0):
        """Update monitor."""
        self._monitor.update(tokens_generated, tokens_per_sec)

    def done(self):
        """Complete monitoring."""
        self._monitor.done()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.done()


def format_bytes(n: int) -> str:
    """Format bytes into human readable string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def format_duration(seconds: float) -> str:
    """Format seconds into human readable duration."""
    if seconds < 1.0:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60.0:
        return f"{seconds:.1f}s"
    elif seconds < 3600.0:
        return f"{seconds/60:.0f}m {seconds%60:.0f}s"
    else:
        return f"{seconds/3600:.0f}h {seconds%3600/60:.0f}m"


def pretty_stats(stats: Dict[str, Any]) -> str:
    """Format runtime stats into a readable string."""
    lines = [
        "┌─────────────────────────────────┐",
        "│        OK Runtime Stats         │",
        "├─────────────────────────────────┤",
    ]

    def add_row(label: str, value: str):
        lines.append(f"│ {label:<20} {value:>12} │")

    if "model" in stats:
        model_info = stats["model"]
        add_row("Model:", model_info.get("format", "unknown"))
        size = model_info.get("file_size_gb", 0)
        add_row("Size:", f"{size:.2f}GB")

    if "engine" in stats:
        engine = stats["engine"]
        add_row("Experts loaded:", str(engine.get("experts_loaded", 0)))

        if "cache_stats" in engine:
            cache = engine["cache_stats"]
            add_row("Cache hit rate:", f"{cache.get('hit_rate', 0):.1%}")
            add_row("Cache size:", f"{cache.get('size', 0)}")
            mem_mb = cache.get("memory_mb", 0)
            add_row("Cache memory:", f"{mem_mb:.1f}MB")

    if "prefetch" in stats:
        prefetch = stats["prefetch"]
        add_row("Prefetch rate:", f"{prefetch.get('prefetch_hit_rate', 0):.1%}")

    if "config" in stats:
        config = stats["config"]
        add_row("Device:", config.get("device", "unknown"))
        add_row("Precision:", config.get("precision", "unknown"))
        add_row("Memory limit:", f"{config.get('memory_limit_mb', 0)}MB")

    lines.append("└─────────────────────────────────┘")
    return "\n".join(lines)
