"""CLI for TAU Runtime.

Provides:
- `tau run` — Run inference from CLI
- `tau chat` — Interactive chat mode
- `tau serve` — Start OpenAI-compatible API server
- `tau info` — Show model/runtime info
- `tau experiment` — Run automated experiments

All output styled in green for the tau brand.
"""

import argparse
import json
import sys
import time
import logging
from pathlib import Path
from typing import Optional

from ok.config import OKConfig
from ok.runtime import OKRuntime

logger = logging.getLogger(__name__)

# ─── Green Color Styling ─────────────────────────────────────────────
# ANSI color codes for green theme
GREEN = "\033[92m"
BOLD_GREEN = "\033[1;92m"
DIM_GREEN = "\033[2;92m"
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"


def _green(text: str, bold: bool = False) -> str:
    """Wrap text in green ANSI codes."""
    prefix = BOLD_GREEN if bold else GREEN
    return f"{prefix}{text}{RESET}"


def _print_banner():
    """Print the TAU banner in green."""
    banner = r"""
 ╔══════════════════════════════════════════════════════╗
 ║                                                      ║
 ║   ████████╗ ██████╗     ██████╗ ████████╗            ║
 ║   ╚══██╔══╝██╔═══██╗    ██╔══██╗╚══██╔══╝            ║
 ║      ██║   ██║   ██║    ██████╔╝   ██║               ║
 ║      ██║   ██║   ██║    ██╔═══╝    ██║               ║
 ║      ██║   ╚██████╔╝    ██║        ██║               ║
 ║      ╚═╝    ╚═════╝     ╚═╝        ╚═╝               ║
 ║                                                      ║
 ║        Lightweight LLM Runtime for Old Laptops       ║
 ║                                                      ║
 ╚══════════════════════════════════════════════════════╝
"""
    print(_green(banner))


def _print_header(text: str):
    """Print a section header in bold green."""
    print(f"\n{_green('━' * 50, bold=True)}")
    print(_green(f"  {text}", bold=True))
    print(_green('━' * 50, bold=True))


def _print_kv(key: str, value: str):
    """Print a key-value pair with green styling."""
    print(f"  {_green(key + ':'):20} {value}")


def _print_success(text: str):
    """Print a success message in green."""
    print(f"  {_green('✓')} {text}")


def _print_info(text: str):
    """Print an info message in dim green."""
    print(f"  {_green(text, bold=False)}")


def _print_error(text: str):
    """Print an error message in bold red."""
    print(f"  {_green('✗', bold=True)} {text}")


# ─── Commands ─────────────────────────────────────────────────────────

def cmd_run(args):
    """Run inference from CLI."""
    _print_banner()

    config = OKConfig(
        model_path=args.model,
        precision=args.precision or "auto",
        num_threads=args.threads or 4,
        verbose=args.verbose,
    )

    if args.ram_preset:
        config = OKConfig.for_ram(args.ram_preset)
        config.model_path = args.model

    _print_header("Loading Model")
    _print_kv("Model", args.model)
    _print_kv("Precision", config.precision)
    _print_kv("Threads", str(config.num_threads))
    _print_kv("Memory Limit", f"{config.memory_limit_mb}MB")

    runtime = OKRuntime(config)

    if not runtime.load(args.model):
        _print_error(f"Failed to load model from {args.model}")
        sys.exit(1)

    _print_success("Model loaded successfully")

    prompt = args.prompt
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read()

    if not prompt:
        _print_error("No prompt provided. Use -p or pipe input.")
        sys.exit(1)

    _print_header("Generating")
    _print_kv("Max Tokens", str(args.max_tokens))
    _print_kv("Temperature", str(args.temperature))
    print()

    start = time.monotonic()
    token_count = 0

    for token in runtime.generate(
        prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    ):
        print(token, end="", flush=True)
        token_count += 1

    elapsed = time.monotonic() - start

    _print_header("Stats")
    _print_kv("Tokens Generated", str(token_count))
    _print_kv("Time", f"{elapsed:.2f}s")
    _print_kv("Speed", _green(f"{token_count/max(elapsed, 0.001):.2f} tok/s", bold=True))

    runtime.close()


def cmd_chat(args):
    """Interactive chat mode."""
    _print_banner()

    config = OKConfig(
        model_path=args.model,
        verbose=args.verbose,
    )

    runtime = OKRuntime(config)

    if not runtime.load(args.model):
        _print_error("Failed to load model")
        sys.exit(1)

    _print_success("Model loaded")
    print()
    _print_info("TAU Chat — type 'quit' or 'exit' to leave")
    print(_green("━" * 50))
    print()

    messages = []
    while True:
        try:
            user_input = input(f"{_green('You:', bold=True)} ")
        except (EOFError, KeyboardInterrupt):
            break

        if user_input.lower() in ("quit", "exit", "q"):
            break

        if not user_input.strip():
            continue

        messages.append({"role": "user", "content": user_input})

        print(f"{_green('TAU:', bold=True)} ", end="", flush=True)
        response = ""
        for token in runtime.generate(
            runtime._format_chat(messages),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        ):
            print(token, end="", flush=True)
            response += token

        messages.append({"role": "assistant", "content": response})
        print(f"\n{_green('━' * 50)}\n")

    print(f"\n{_green('Goodbye!', bold=True)}")
    runtime.close()


def cmd_serve(args):
    """Start OpenAI-compatible API server."""
    try:
        from flask import Flask, request, jsonify, Response
    except ImportError:
        _print_error("Flask required for server mode. Install with: pip install flask")
        sys.exit(1)

    config = OKConfig(
        model_path=args.model,
        verbose=args.verbose,
    )

    runtime = OKRuntime(config)
    if not runtime.load(args.model):
        _print_error("Failed to load model")
        sys.exit(1)

    app = Flask(__name__)

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_completions():
        data = request.json

        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 256)
        temperature = data.get("temperature", 0.7)
        stream = data.get("stream", False)

        prompt = runtime._format_chat(messages)

        if stream:
            def generate():
                for token in runtime.generate(
                    prompt, max_tokens=max_tokens, temperature=temperature
                ):
                    chunk = {
                        "id": "tau-chat-completion",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": args.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": token},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                # Final chunk
                final = {
                    "id": "tau-chat-completion",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": args.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                }
                yield f"data: {json.dumps(final)}\n\n"
                yield "data: [DONE]\n\n"

            return Response(generate(), mimetype="text/event-stream")
        else:
            response = runtime.chat(messages, max_tokens, temperature)
            return jsonify({
                "id": "tau-chat-completion",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": args.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": response,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            })

    @app.route("/v1/completions", methods=["POST"])
    def completions():
        data = request.json
        prompt = data.get("prompt", "")
        max_tokens = data.get("max_tokens", 128)
        temperature = data.get("temperature", 0.7)

        response = ""
        for token in runtime.generate(
            prompt, max_tokens=max_tokens, temperature=temperature
        ):
            response += token

        return jsonify({
            "id": "tau-completion",
            "object": "text_completion",
            "created": int(time.time()),
            "model": args.model,
            "choices": [
                {
                    "text": response,
                    "index": 0,
                    "finish_reason": "stop",
                }
            ],
        })

    @app.route("/v1/models", methods=["GET"])
    def list_models():
        return jsonify({
            "object": "list",
            "data": [
                {
                    "id": args.model,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "tau",
                }
            ],
        })

    @app.route("/tau/stats", methods=["GET"])
    def stats():
        return jsonify(runtime.get_stats())

    host = args.host or "127.0.0.1"
    port = args.port or 8000

    _print_banner()
    _print_header("TAU Runtime API Server")
    _print_kv("Model", args.model)
    _print_kv("Listening", f"http://{host}:{port}")
    print()
    _print_info("Endpoints:")
    print(f"  {_green('POST')} /v1/chat/completions")
    print(f"  {_green('POST')} /v1/completions")
    print(f"  {_green('GET')}  /v1/models")
    print(f"  {_green('GET')}  /tau/stats")
    print()

    app.run(host=host, port=port, debug=args.verbose)


def cmd_info(args):
    """Show model and runtime info."""
    _print_banner()

    ram = args.ram_preset if hasattr(args, 'ram_preset') else 8
    config = OKConfig.for_ram(ram)

    _print_header(f"TAU Runtime Info ({ram}GB Preset)")
    _print_kv("Memory Limit", f"{config.memory_limit_mb}MB")
    _print_kv("Precision", config.precision)
    _print_kv("Device", config.device)
    _print_kv("Cache Size", str(config.cache_size))
    _print_kv("Prefetch Depth", str(config.prefetch_depth))
    _print_kv("Threads", str(config.num_threads))
    _print_kv("Max Context", str(config.max_context))
    print()


def cmd_experiment(args):
    """Run automated experiments."""
    from ok.experiments import ExperimentRunner

    _print_banner()

    ram = args.ram_preset if hasattr(args, 'ram_preset') else 8
    config = OKConfig.for_ram(ram)

    runner = ExperimentRunner(
        model_path=args.model,
        base_config=config,
        results_dir=args.results_dir or "tau_experiments",
    )

    _print_header("Starting Experiments")
    _print_kv("Model", args.model)
    _print_kv("Max Experiments", str(args.max_experiments or 50))
    _print_kv("Time Budget", f"{args.time_budget or 300}s per experiment")
    _print_kv("Results Dir", str(runner.results_dir))
    print()

    accepted = runner.run_experiments(
        max_experiments=args.max_experiments or 50,
        time_budget_sec=args.time_budget or 300,
    )

    _print_header("Results")
    _print_kv("Accepted", _green(str(len(accepted)), bold=True))

    if accepted:
        best = runner.get_best_config()
        if best:
            best_path = str(runner.results_dir / "best_config.json")
            best.save(best_path)
            _print_kv("Best Config", best_path)

    runner.save_results()
    _print_kv("Results File", str(runner.results_dir / "results.json"))
    print()
    _print_success("Experiments complete")


# ─── Main Entry Point ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="tau",
        description=_green("TAU Runtime — Lightweight local LLM inference for old laptops", bold=False),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
{_green('Examples:', bold=True)}
  {_green('tau run')} model.gguf -p "Hello, AI!"
  {_green('tau chat')} model.gguf
  {_green('tau serve')} model.gguf --port 8000
  {_green('tau info')} --ram-preset 8
  {_green('tau experiment')} model.gguf --max-experiments 50
""",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # `tau run` — inference
    run_parser = subparsers.add_parser("run", help="Run inference")
    run_parser.add_argument("model", help="Path to model file")
    run_parser.add_argument("-p", "--prompt", help="Input prompt")
    run_parser.add_argument("-m", "--max-tokens", type=int, default=128)
    run_parser.add_argument("-t", "--temperature", type=float, default=0.7)
    run_parser.add_argument("--top-p", type=float, default=0.9)
    run_parser.add_argument("--top-k", type=int, default=40)
    run_parser.add_argument("--precision", choices=["int4", "int8", "fp16", "auto"])
    run_parser.add_argument("--threads", type=int, default=4)
    run_parser.add_argument("--ram-preset", type=int, choices=[4, 8, 16])
    run_parser.add_argument("-v", "--verbose", action="store_true")
    run_parser.set_defaults(func=cmd_run)

    # `tau chat` — interactive chat
    chat_parser = subparsers.add_parser("chat", help="Interactive chat mode")
    chat_parser.add_argument("model", help="Path to model file")
    chat_parser.add_argument("-m", "--max-tokens", type=int, default=256)
    chat_parser.add_argument("-t", "--temperature", type=float, default=0.7)
    chat_parser.add_argument("-v", "--verbose", action="store_true")
    chat_parser.set_defaults(func=cmd_chat)

    # `tau serve` — API server
    serve_parser = subparsers.add_parser("serve", help="Start API server")
    serve_parser.add_argument("model", help="Path to model file")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("-v", "--verbose", action="store_true")
    serve_parser.set_defaults(func=cmd_serve)

    # `tau info` — show info
    info_parser = subparsers.add_parser("info", help="Show runtime info")
    info_parser.add_argument("--ram-preset", type=int, default=8)
    info_parser.set_defaults(func=cmd_info)

    # `tau experiment` — automated experiments
    exp_parser = subparsers.add_parser("experiment", help="Run experiments")
    exp_parser.add_argument("model", help="Path to model file")
    exp_parser.add_argument("--results-dir", default="tau_experiments")
    exp_parser.add_argument("--max-experiments", type=int, default=50)
    exp_parser.add_argument("--time-budget", type=int, default=300)
    exp_parser.add_argument("--ram-preset", type=int, default=8)
    exp_parser.set_defaults(func=cmd_experiment)

    args = parser.parse_args()

    if args.command is None:
        _print_banner()
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
