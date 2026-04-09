"""Quick start example for OK Runtime.

This script demonstrates basic usage:
1. Load a model
2. Generate text
3. View stats
"""

from ok import OKRuntime, OKConfig


def main():
    print("OK Runtime - Quick Start Example")
    print("=" * 50)

    # Create runtime with auto-detected config
    # (Or use OKConfig.for_ram(8) for 8GB preset)
    runtime = OKRuntime()

    # Load a model (replace with actual path)
    model_path = "path/to/your/model.gguf"

    print(f"\nLoading model: {model_path}")
    print("(Note: This is a demo - replace with actual model path)")

    # In production, you would do:
    # if not runtime.load(model_path):
    #     print("Failed to load model")
    #     return

    # For demo purposes, we'll show the config
    print(f"\nRuntime Configuration:")
    print(f"  Memory limit: {runtime.config.memory_limit_mb}MB")
    print(f"  Precision: {runtime.config.precision}")
    print(f"  Device: {runtime.config.device}")
    print(f"  Cache size: {runtime.config.cache_size}")
    print(f"  Prefetch depth: {runtime.config.prefetch_depth}")
    print(f"  Threads: {runtime.config.num_threads}")

    # Example: Generate text (would work with actual model)
    print(f"\nExample generation:")
    print(f"  Prompt: 'The future of AI is...'")
    print(f"  (Generation requires actual model file)")

    # Show stats
    stats = runtime.get_stats()
    print(f"\nRuntime Stats:")
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")

    runtime.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
