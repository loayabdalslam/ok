# OK Runtime Architecture Document

## Research Synthesis

OK Runtime synthesizes four breakthrough approaches from 2023-2026:

---

### 1. flash-moe (danveloper/flash-moe)
**Running a 400B model on a MacBook with 48GB RAM**

#### Key Insights:
- **SSD Streaming Works**: Stream 209GB model from SSD at 1.4-1.8 GB/s per token
- **Trust OS Page Cache**: Custom LRU caches were slower. macOS page cache achieves 71% natural hit rate
- **Only Load Active Experts**: Qwen397B has 512 experts per layer, but only K=4 activate per token
- **Parallel pread()**: Load multiple experts simultaneously using GCD dispatch groups
- **Serial Pipeline is Optimal**: SSD DMA and GPU compute share memory controller — can't overlap profitably

#### Architecture:
```
Non-expert weights: 5.5GB mmap'd (read-only, stays in RAM)
Expert weights: Streamed from SSD on-demand (~6.75MB each)
Scratch buffers: ~200MB Metal GPU buffers
Total RAM: ~6GB fixed, rest for OS + page cache
```

#### Performance (M3 Max, 48GB):
- 4-bit + FMA: 4.36 tok/s
- 2-bit experts: 5.74 tok/s (breaks JSON reliability)
- Average layer time: 4.28ms
  - Attention: 1.22ms GPU
  - SSD I/O: 2.41ms
  - Expert encode: 0.04ms

#### Discarded Optimizations:
- LZ4 compression: -13% (slower than benefit)
- F_RDADVISE prefetch: -73% (memory controller contention)
- Custom GPU LRU: Slower than OS cache
- Speculative routing: Ineffective for per-token MoE I/O

#### OK Runtime Implementation:
- `model_loader.py`: ExpertStreamLoader with parallel pread()
- `expert_cache.py`: LRUCache (but trust OS cache primarily)
- `shaders.metal`: Int4/int8 dequantization kernels
- Follow flash-moe's memory layout exactly

---

### 2. Apple's "LLM in a Flash" (arXiv:2312.11514)
**Run models 2x larger than available DRAM**

#### Key Insights:
- **Inference Cost Model**: Mathematical model of flash memory characteristics
- **Row-Column Bundling**: Organize weights into contiguous chunks for sequential reads
- **Windowing**: Reuse previously activated neurons across inference steps
- **Sparsity Awareness**: Only load what's needed for current computation

#### Architecture:
```
1. Store LLM parameters in flash memory
2. Load into DRAM on-demand per layer
3. Hardware-informed framework guides loading
4. Context-adaptive loading minimizes transfer volume
```

#### Performance:
- 4-5x speedup over naive loading (CPU)
- 20-25x speedup over naive loading (GPU)
- Models up to 2x DRAM size run successfully

#### OK Runtime Implementation:
- Expert index file for fast offset lookups (avoids scanning)
- Contiguous SSD reads via row-column bundling
- Windowed reuse of recently active experts
- Inference cost model in config selection

---

### 3. mlx-flash (matt-k-wong/mlx-flash)
**MLX weight streaming with MPC-lite prefetch**

#### Key Insights:
- **Predictive I/O Scheduler**: Fetch Layer N+1 while computing Layer N
- **MPC-Lite Controller**: Model Predictive Control maximizes tok/s
- **Token Bucket Actuator**: Micro-sleeps pace SSD reads, prevent bursts
- **Hybrid KV Cache**: Recent 128 tokens in FP16, older context quantized to disk
- **Synchronous Execution**: Layer-by-layer mx.eval() prevents memory spikes

#### Architecture:
```
Holistic Model Patching:
- Wrap original layers in StreamingProxy
- Preserve native __call__ method
- Intercept forward passes for I/O coordination

Execution Flow:
1. GPU processes Layer N
2. CPU prefetches Layer N+1 experts
3. mx.eval() synchronizes
4. Repeat for next layer
```

#### Performance:
- Run 30B models on 16GB RAM
- Run 70B+ models on 32GB RAM
- <5% GPU idle time with prefetch
- Bit-perfect parity with standard MLX (0.0 loss delta)

#### OK Runtime Implementation:
- `prefetch.py`: PredictiveExpertPredictor + PrefetchScheduler
- Token bucket rate limiter for I/O pacing
- Async prefetch during compute gaps
- Adaptive prefetch depth based on throughput

---

### 4. Karpathy's autoresearch (karpathy/autoresearch)
**Autonomous ML research via AI agents**

#### Key Insights:
- **Fixed Time Budget**: 5-minute wall-clock experiments (~12/hour)
- **Single File Modification**: Only edit train.py (keeps diffs manageable)
- **Accept/Reject Loop**: Parse logs, keep improvements, discard regressions
- **Human-in-the-Loop**: Refine program.md based on overnight results
- **~100 Experiments/Night**: Autonomous iteration at scale

#### Architecture:
```
prepare.py: Fixed constants, data prep, eval utilities (NOT modified)
train.py:   Full model + training loop (ONLY file modified by agent)
program.md: Instructions for AI agent (edited by human)

Loop:
1. Agent edits train.py
2. Run training (5 min budget)
3. Evaluate val_bpb
4. Accept if improved, reject if worse
5. Repeat
```

#### OK Runtime Implementation:
- `experiments.py`: ExperimentRunner for config optimization
- Grid search over precision, cache size, prefetch depth, threads
- Composite score: tok/s (40%) + cache hit (30%) + memory (20%) + prefetch (10%)
- Overnight autonomous optimization of runtime config

---

## OK Runtime Architecture

### Design Principles

1. **SSD as Active Memory**: Not swap, not paging — intelligent streaming
2. **Trust OS Cache**: Don't fight the OS page cache (71% hit rate)
3. **Predictive Prefetching**: Overlap I/O with compute (mlx-flash MPC)
4. **Minimal RAM Footprint**: Only active experts in RAM, rest on SSD
5. **Adaptive Precision**: int4/int8/fp16 based on available memory
6. **Hardware-Aware**: Optimize for actual hardware, not theoretical

### Memory Layout (8GB Laptop Example)

```
┌─────────────────────────────────────┐
│  OK Runtime Memory Map (8GB)        │
├─────────────────────────────────────┤
│                                     │
│  Non-expert weights:  5.5GB (mmap)  │  ← Stays in RAM
│  Expert cache:        1.0GB         │  ← 64 slots, LRU
│  KV cache:            0.5GB         │  ← Context window
│  Scratch buffers:     0.2GB         │  │  Compute temp
│  Python/runtime:      0.3GB         │  │  Overhead
│  ─────────────────────────          │
│  Total OK Runtime:    7.5GB         │
│                                     │
│  OS + other apps:     0.5GB         │  ← Minimal
│  Page cache (SSD):    dynamic       │  ← Trust OS
│                                     │
└─────────────────────────────────────┘
```

### Token Generation Flow

```
Input Token
    │
    ├─ 1. Embedding Lookup (non-expert, mmap'd)
    │
    ├─ 2. For Each Layer (0..59):
    │   │
    │   ├─ 2a. Attention (non-expert weights)
    │   │   └─ Q, K, V projections from mmap'd weights
    │   │
    │   ├─ 2b. Expert Routing
    │   │   └─ Gate network selects K=4 experts
    │   │
    │   ├─ 2c. Expert Loading
    │   │   ├─ Check cache (LRU, ~60% hit rate)
    │   │   ├─ If miss: stream from SSD via pread()
    │   │   └─ Prefetch next layer's experts async
    │   │
    │   └─ 2d. Expert Forward Pass
    │       └─ Metal/CPU compute on loaded experts
    │
    ├─ 3. Combine Expert Outputs
    │   └─ Weighted sum + residual connection
    │
    ├─ 4. Final RMS Norm
    │
    └─ 5. Output Projection → Logits → Sample Next Token
```

### Performance Model

For a 7B model on 8GB laptop (int8):

```
Per Token:
- SSD reads: ~500MB (K=4 experts × 60 layers × ~2MB each)
- SSD bandwidth: 3 GB/s (typical NVMe)
- SSD time: 500MB / 3GB/s = 167ms
- Compute time: ~50ms (CPU, 4 threads)
- Total: ~220ms = 4.5 tok/s

With Prefetch (overlap I/O with compute):
- Effective time: max(SSD, compute) = 167ms
- Total: ~170ms = 5.9 tok/s

With Cache (60% hit rate):
- Cache reduces SSD reads by 60%
- Effective SSD reads: 200MB
- Total: ~120ms = 8.3 tok/s
```

### Configuration Presets

| Parameter | 4GB (int4) | 8GB (int8) | 16GB (fp16) |
|-----------|------------|------------|-------------|
| memory_limit_mb | 3500 | 6500 | 12000 |
| stream_chunk_mb | 32 | 64 | 128 |
| cache_size | 32 | 64 | 128 |
| prefetch_depth | 4 | 8 | 12 |
| num_threads | 2 | 4 | 6 |
| precision | int4 | int8 | fp16 |
| max_context | 2048 | 4096 | 8192 |
| Expected tok/s (7B) | 2-4 | 4-8 | 8-15 |

---

## Implementation Details

### SSD Streaming (model_loader.py)

```python
class ExpertStreamLoader:
    """
    Parallel pread()-based expert loading.
    
    On macOS: GCD dispatch groups for parallel I/O
    On Windows: ThreadPoolExecutor with seek+read
    On Linux: posix_fadvise + aio_read
    """
    
    def load_experts(self, layer_expert_ids):
        # Parallel load (like flash-moe's GCD groups)
        futures = {}
        for layer, expert_id in layer_expert_ids:
            futures[(layer, expert_id)] = executor.submit(
                self._load_expert, (layer, expert_id)
            )
        
        # Wait for all
        return {k: f.result() for k, f in futures.items()}
```

### Expert Prediction (prefetch.py)

```python
class ExpertPredictor:
    """
    Markov chain predictor for expert usage.
    
    Tracks: (layer, current_experts) -> next_experts
    Uses temporal locality: experts tend to repeat
    """
    
    def predict(self, current_experts):
        if len(self._history) < 4:
            return current_experts  # Not enough data
        
        # Look up most likely next experts
        key = tuple(sorted(current_experts))
        transitions = self._transitions.get(key, {})
        
        if transitions:
            return max(transitions, key=transitions.get)
        else:
            return current_experts  # Assume repetition
```

### MPC-Lite Prefetch (prefetch.py)

```python
class PrefetchScheduler:
    """
    Token bucket actuator for I/O pacing.
    
    Prevents I/O bursts that cause GPU idle.
    Adapts prefetch depth based on throughput.
    """
    
    def should_prefetch(self):
        # Check memory pressure
        if memory_percent > 85:
            self._token_bucket *= 0.9
            return False
        
        # Recharge token bucket
        self._token_bucket = min(1.0, bucket + elapsed * 0.1)
        return self._token_bucket > 0.5
```

### Automated Experiments (experiments.py)

```python
class ExperimentRunner:
    """
    Karpathy-style automated optimization.
    
    1. Grid search over config params
    2. Fixed time budget per experiment
    3. Accept improvements, discard regressions
    4. Return best config for hardware
    """
    
    def run_experiments(self, param_grid, max_experiments=100):
        configs = grid_to_configs(param_grid)
        
        for config in configs[:max_experiments]:
            metrics = self._run_single_experiment(config, time_budget=300)
            score = composite_score(metrics)
            
            if score > threshold:
                accepted.append((config, metrics, score))
        
        return max(accepted, key=lambda x: x[2])
```

---

## File Structure

```
ok/
├── __init__.py              # Package exports
├── config.py                # OKConfig with RAM presets
├── model_loader.py          # SSD streaming (flash-moe)
├── expert_cache.py          # LRU expert cache
├── prefetch.py              # Predictive prefetch (mlx-flash)
├── inference_engine.py      # Core inference + memory mgmt
├── runtime.py               # OKRuntime main class
├── experiments.py           # Automated experiments (Karpathy)
├── cli.py                   # CLI + API server
├── monitor.py               # Progress UI + stats
└── shaders.metal            # GPU compute kernels

tests/
└── test_ok_runtime.py       # Test suite

docs/
└── QUICKSTART.md            # Quick start guide

README.md                    # Full documentation
setup.py                     # Package setup
pyproject.toml              # Modern Python packaging
requirements.txt            # Dependencies
LICENSE                     # MIT License
.gitignore                  # Git ignore rules
example.py                  # Quick start example
```

---

## Future Work

### Short Term
- [ ] Full GGUF parser (parse metadata, build expert index)
- [ ] SentencePiece tokenizer integration
- [ ] Prefill caching for multi-turn conversations
- [ ] Better Windows async I/O support

### Medium Term
- [ ] Metal shader optimizations (fused kernels)
- [ ] Dense model optimizations (up to 4x faster)
- [ ] ONNX export support
- [ ] CUDA kernels for NVIDIA GPUs

### Long Term
- [ ] Web UI for monitoring
- [ ] Docker image for deployment
- [ ] Multi-GPU support
- [ ] Speculative decoding
- [ ] KV cache compression

---

## References

1. **flash-moe**: https://github.com/danveloper/flash-moe
2. **Apple LLM in a Flash**: https://arxiv.org/abs/2312.11514
3. **mlx-flash**: https://github.com/matt-k-wong/mlx-flash
4. **Karpathy autoresearch**: https://github.com/karpathy/autoresearch
5. **Qwen3.5-397B**: https://huggingface.co/Qwen/Qwen3.5-397B

---

*"The laptop is becoming the data center."*

OK Runtime makes frontier-quality models accessible on consumer hardware, with zero cloud dependency, zero per-token cost, and complete privacy.

Built for the 99% of laptops that don't have 48GB of RAM.
