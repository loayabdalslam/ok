# Quick Start Guide — OK Runtime

## Installation

### Option 1: Install from PyPI (Coming Soon)
```bash
pip install ok-runtime
```

### Option 2: Install from Source (Recommended Now)

```bash
# Clone the repository
git clone https://github.com/your-org/ok-runtime.git
cd ok-runtime

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Option 3: Minimal Install (No Extras)
```bash
pip install numpy
# Then add the ok/ folder to your PYTHONPATH
export PYTHONPATH=/path/to/ok-runtime:$PYTHONPATH
```

---

## Usage

### 1. Python API

#### Basic Usage
```python
from ok import OKRuntime

# Auto-detects RAM and configures
runtime = OKRuntime()

# Load your model
runtime.load("path/to/model.gguf")

# Generate text
for token in runtime.generate("Hello, tell me about AI:"):
    print(token, end="", flush=True)

runtime.close()
```

#### Configured for Specific Hardware
```python
from ok import OKRuntime, OKConfig

# For 4GB laptop
config = OKConfig.for_ram(4)
runtime = OKRuntime(config)

# For 8GB laptop
config = OKConfig.for_ram(8)
runtime = OKRuntime(config)

# For 16GB laptop
config = OKConfig.for_ram(16)
runtime = OKRuntime(config)
```

#### Custom Configuration
```python
from ok import OKConfig, OKRuntime

config = OKConfig(
    memory_limit_mb=6500,       # Max RAM to use (MB)
    stream_chunk_mb=64,         # SSD read chunk size
    cache_size=64,              # Expert cache slots
    prefetch_depth=8,           # How far ahead to prefetch
    num_threads=4,              # CPU threads
    precision="int8",           # Weight precision
    max_context=4096,           # Max context window
)

runtime = OKRuntime(config)
runtime.load("model.gguf")
```

#### Chat Mode
```python
from ok import OKRuntime

runtime = OKRuntime()
runtime.load("model.gguf")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain quantum computing"},
]

response = runtime.chat(messages, max_tokens=256)
print(response)
```

#### Streaming Generation
```python
from ok import OKRuntime

runtime = OKRuntime()
runtime.load("model.gguf")

for token in runtime.generate("Write a poem about", max_tokens=128):
    print(token, end="", flush=True)
```

---

### 2. CLI Commands

#### Run Inference
```bash
tau run model.gguf -p "Write a story about AI"

# With options
tau run model.gguf \
  -p "Explain quantum physics" \
  --max-tokens 256 \
  --temperature 0.7 \
  --top-p 0.9 \
  --threads 4
```

#### Interactive Chat
```bash
tau chat model.gguf

# With options
tau chat model.gguf --max-tokens 512 --temperature 0.8
```

#### Start API Server
```bash
tau serve model.gguf --port 8000

# Custom host/port
tau serve model.gguf --host 0.0.0.0 --port 3000
```

#### View Runtime Info
```bash
tau info
```

#### Run Automated Experiments
```bash
tau experiment model.gguf \
  --max-experiments 50 \
  --time-budget 300 \
  --results-dir my_experiments
```

---

### 3. OpenAI-Compatible API

Once the server is running (`ok serve`), use it with any OpenAI client:

#### Python (openai library)
```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="ok-local",  # Not actually used
)

# Chat completion
response = client.chat.completions.create(
    model="model.gguf",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

#### cURL
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "model.gguf",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

#### Streaming with cURL
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "model.gguf",
    "messages": [{"role": "user", "content": "Tell me a story"}],
    "stream": true
  }'
```

---

## Getting Models

### Download GGUF Models

1. **Hugging Face**
   ```bash
   # Example: Download Qwen 7B GGUF
   pip install huggingface-hub
   huggingface-cli download TheBloke/qwen-7B-GGUF qwen-7b.Q4_K_M.gguf
   ```

2. **Popular Repositories**
   - [TheBloke](https://huggingface.co/TheBloke) — Quantized models
   - [Qwen](https://huggingface.co/Qwen) — Official Qwen models
   - [bartowski](https://huggingface.co/bartowski) — High-quality GGUF conversions

### Supported Formats
- **GGUF** (Recommended) — Best compatibility
- **Safetensors** — Supported with index file
- **Custom binary** — Requires repacking

---

## Performance Tuning

### For 4GB RAM Laptops
```python
config = OKConfig.for_ram(4)
# int4 precision, 2 threads, 32-slot cache
# Expected: 2-4 tok/s for 7B models
```

**Tips:**
- Close all other applications
- Use int4 quantized models
- Keep context window small (`--max-tokens 64`)
- Disable prefetch if SSD is slow

### For 8GB RAM Laptops
```python
config = OKConfig.for_ram(8)
# int8 precision, 4 threads, 64-slot cache
# Expected: 4-8 tok/s for 7B models
```

**Tips:**
- Use int8 or Q4_K_M GGUF models
- Cache size 64 is optimal
- Prefetch depth 8 balances I/O and memory

### For 16GB RAM Laptops
```python
config = OKConfig.for_ram(16)
# fp16 precision, 6 threads, 128-slot cache
# Expected: 8-15 tok/s for 7B models
```

**Tips:**
- Can run Q5_K_M or Q6_K models
- Increase cache to 128 or 256
- Aggressive prefetching works well

---

## Automated Experiments

Find the optimal configuration for your specific hardware:

```python
from ok.experiments import ExperimentRunner

runner = ExperimentRunner(
    model_path="model.gguf",
    results_dir="my_experiments",
)

# Run experiments (takes ~4 hours for 50 experiments)
accepted = runner.run_experiments(
    param_grid={
        "precision": ["int4", "int8"],
        "cache_size": [32, 64, 128],
        "prefetch_depth": [4, 8, 12],
        "num_threads": [2, 4, 6],
    },
    max_experiments=50,
    time_budget_sec=300,  # 5 minutes per experiment
)

# Get best config
best = runner.get_best_config()
if best:
    best.save("optimal_config.json")
    print(f"Best config saved. Score: {best.score}")

# View results
runner.save_results()
runner.plot_results()
```

Results are saved to `my_experiments/`:
- `results.json` — All experiment data
- `experiment_log.jsonl` — Append-only log
- `best_config.json` — Optimal configuration
- `results_plot.png` — Performance charts

---

## Troubleshooting

### "Model not found" Error
```bash
# Check file exists and is readable
ls -lh model.gguf

# Use absolute path
ok run /absolute/path/to/model.gguf
```

### Out of Memory
```python
# Reduce memory limit
config = OKConfig(
    memory_limit_mb=3000,  # Lower limit
    cache_size=32,         # Smaller cache
    prefetch_depth=4,      # Less prefetch
)
```

### Slow Generation
- Check SSD health (slow SSD = slow streaming)
- Reduce `prefetch_depth` to avoid I/O contention
- Try different `stream_chunk_mb` (32 or 64)
- Ensure no other disk-heavy apps running

### Tokenizer Not Found
```python
# Specify tokenizer path explicitly
config = OKConfig(
    tokenizer_path="path/to/tokenizer.model",
)
runtime = OKRuntime(config)
```

### Windows-Specific Issues
- Use WSL2 for better performance
- Ensure model files are on fast SSD (not HDD)
- NTFS file permissions: ensure read access

---

## Next Steps

1. **Read the full documentation**: See [README.md](../README.md)
2. **Explore the API**: Check `ok/runtime.py` for all methods
3. **Join the community**: [GitHub Discussions](https://github.com/your-org/ok-runtime/discussions)
4. **Contribute**: See [CONTRIBUTING.md](../CONTRIBUTING.md)

---

## Example Projects

### Simple Chatbot
```python
from ok import OKRuntime

runtime = OKRuntime()
runtime.load("model.gguf")

print("OK Chatbot (type 'quit' to exit)")
history = []

while True:
    user = input("\nYou: ")
    if user.lower() == "quit":
        break

    history.append({"role": "user", "content": user})
    prompt = runtime._format_chat(history)

    print("Bot: ", end="")
    response = ""
    for token in runtime.generate(prompt, max_tokens=256):
        print(token, end="", flush=True)
        response += token

    history.append({"role": "assistant", "content": response})

runtime.close()
```

### Batch Text Generation
```python
from ok import OKRuntime

runtime = OKRuntime()
runtime.load("model.gguf")

prompts = [
    "Write a haiku about",
    "Explain machine learning in one sentence:",
    "The future of technology is",
]

for prompt in prompts:
    print(f"\nPrompt: {prompt}")
    response = ""
    for token in runtime.generate(prompt, max_tokens=64):
        response += token
    print(f"Response: {response}")

runtime.close()
```

---

**The laptop is becoming the data center.** 🚀
