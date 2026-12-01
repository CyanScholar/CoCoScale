<h1 align="center">CoCoScale</h1>
<p align="center">A lightweight LLM inference engine with cross-GPU layer management, layer replication and attention offloading.</p>
<p align="center">轻量级 LLM 推理引擎：跨 GPU 层管理、层复制并行与注意力卸载。</p>

**English** | [简体中文](README.zh-CN.md)

## 🧭 Overview

CoCoScale is a lightweight, vLLM-style LLM inference engine written from scratch. On top of KV block management, Flash Attention and CUDA Graph optimisations, it provides three ways to spread a model across GPUs:

- **Layer device management** — place different layers on different GPUs when a single card runs out of memory;
- **Layer replication** — replicate bottleneck layers onto multiple GPUs and split the batch across them to raise throughput;
- **Attention offloading** — offload attention computation to another GPU along the batch or KV-head dimension.

It also ships an OpenAI-compatible REST API server with streaming output and asynchronous, high-concurrency request handling.

## ✨ Key Features

- 🚀 **High-performance inference** — throughput comparable to vLLM, with Flash Attention and CUDA Graph optimisations
- 🔧 **Cross-GPU layer management** — assigns layers to different GPUs to overcome single-card memory limits
- ⚡ **Layer replication** — replicates bottleneck layers across GPUs and runs them in parallel, significantly improving throughput
- 🧠 **Attention offloading** — two strategies: batch offloading and KV-head offloading
- 🔄 **Adaptive tuning** — automatically adjusts the split ratio based on measured runtimes
- 🌐 **OpenAI-compatible API** — full REST API with streaming output and asynchronous processing

## 📊 Comparison

| Feature | CoCoScale | vLLM | Text-generation-inference |
|---------|-----------|------|---------------------------|
| OpenAI API | ✅ | ✅ | ✅ |
| Async support | ✅ | ✅ | ✅ |
| Layer replication | ✅ | ❌ | ❌ |
| Cross-GPU management | ✅ | ❌ | ❌ |
| Adaptive tuning | ✅ | ❌ | ❌ |
| Attention offloading | ✅ | ❌ | ❌ |
| Lightweight implementation | ✅ | ❌ | ❌ |

## 🚀 Quick Start

### Installation

```bash
# From source
git clone https://github.com/CyanScholar/CoCoScale.git
cd CoCoScale
pip install -e .

# Or directly
pip install git+https://github.com/CyanScholar/CoCoScale.git
```

### Requirements

- Python >= 3.10, < 3.13
- PyTorch >= 2.4.0
- CUDA >= 11.8
- Other dependencies are listed in `pyproject.toml`

### Basic Usage

```bash
# 1. Download a model
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False

# 2. Run the basic example
python examples/basic_inference.py --model 8B

# 3. Run the layer replication example
python examples/layer_replication.py --model 8B --dp_devices 1
```

> The examples load `Qwen3-8B` and friends from `$COCOSCALE_MODELS_DIR` (default `~/models`) and LongBench prompts from `$COCOSCALE_DATA_DIR` (default `~/data`); pass `--longbench_jsonl` to override the prompt file.

## 🌐 OpenAI-Compatible API Server

CoCoScale provides an OpenAI-compatible REST API with asynchronous, concurrent request handling and streaming output.

### Starting the Server

```bash
# Command-line entry point installed with the package
cocoscale \
    --model-path ~/huggingface/Qwen3-0.6B \
    --port 8000 \
    --gpu-memory-utilization 0.6 \
    --enforce-eager

# Equivalent module invocation
python -m cocoscale.entrypoints.openai_api_server --model-path ~/huggingface/Qwen3-0.6B --port 8000
```

**Launch arguments:**
- `--model-path`: path to the model (required)
- `--host`: bind address (default: 0.0.0.0)
- `--port`: port (default: 8000)
- `--tensor-parallel-size`: tensor parallel size (default: 1)
- `--gpu-memory-utilization`: GPU memory utilisation (default: 0.9)
- `--enforce-eager`: force eager execution

### API Endpoints

| Endpoint | Method | Description | Streaming |
|----------|--------|-------------|-----------|
| `/v1/chat/completions` | POST | Chat completion | ✅ |
| `/v1/completions` | POST | Text completion | ✅ |
| `/v1/models` | GET | List available models | - |
| `/health` | GET | Health check | - |

### Capabilities

- ✅ **Asynchronous processing**: supports highly concurrent requests
- ✅ **Streaming output**: Server-Sent Events (SSE)
- ✅ **OpenAI-compatible**: works out of the box with the OpenAI SDK
- ✅ **Batching**: handles many concurrent requests
- ✅ **Lifecycle management**: graceful start-up and shutdown

### Client Examples

#### Synchronous

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"  # CoCoScale does not require authentication
)

# Chat completion
response = client.chat.completions.create(
    model="Qwen3-0.6B",
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.7,
    max_tokens=100
)
print(response.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="Qwen3-0.6B",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

#### Asynchronous (high concurrency)

```python
import asyncio
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"
)

async def main():
    tasks = [
        client.chat.completions.create(
            model="Qwen3-0.6B",
            messages=[{"role": "user", "content": f"What is {i}+{i}?"}],
            max_tokens=50
        )
        for i in range(5)
    ]
    responses = await asyncio.gather(*tasks)
    for i, response in enumerate(responses):
        print(f"Request {i}: {response.choices[0].message.content}")

asyncio.run(main())
```

#### curl

```bash
# Chat completion
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7,
    "max_tokens": 100
  }'

# Streaming
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Count to 5"}],
    "stream": true
  }'
```

### Test Scripts

```bash
# Basic API test (synchronous)
python examples/api_sync.py

# Concurrent API test (asynchronous)
python examples/api_async.py

# Layer replication (baseline vs. replication)
python examples/layer_replication.py --model 8B --baseline
```

**Sample output:**
```
============================================================
  🚀 CoCoScale OpenAI-Compatible API Tests (Async)
============================================================

✅ Server Status: ok
   Engine Running: True

============================================================
  Test 1: Chat Completion
============================================================

🔹 Testing Chat Completion...
✅ Response (0.63s):
   <think>
Okay, the user asked...
```

### Supported Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `temperature` | float | 1.0 | Sampling temperature |
| `max_tokens` | int | 64 | Maximum generation length |
| `stream` | bool | false | Stream the output |
| `messages` | array | - | Chat message list |
| `prompt` | string | - | Text prompt (`/v1/completions`) |

⚠️ **Note**: `top_p`, `n` and `stop` are accepted but have no effect; the underlying engine does not support them yet.

### Architecture

```
Client request → FastAPI async endpoint → AsyncLLMEngine
                                        ↓
                              Background inference loop (continuous)
                                        ↓
                                  LLMEngine.step()
                                        ↓
                              Result returned to the client
```

**Key properties:**
- Request submission is decoupled from inference
- The inference loop runs continuously in the background
- Results are passed through an `asyncio.Queue`
- Requests can be added dynamically

## 📦 Core Features

### 🔧 Layer Device Management

Assign different layers to different GPUs to overcome single-card memory limits.

```python
model = llm.model_runner.model.model

# Move a single layer
model.move_layer_to_device(9, 'cuda:1')

# Batch assignment
model.set_layer_device_distribution({
    9: 'cuda:1',
    10: 'cuda:1',
    15: 'cuda:2'
})
```

### ⚡ Layer Replication

Replicate a bottleneck layer onto another GPU and split the batch so both copies run in parallel, raising throughput.

```python
model = llm.model_runner.model.model

# Basic usage
model.replicate_layer_to_device(9, 'cuda:1', split_ratio=0.5)

# Tuning logs: export COCOSCALE_REPLICA_LOG=1
```

**How it works**: the batch is split between the original layer (GPU 0) and its replica (GPU 1); the split ratio adapts automatically to the measured runtime on each side.

### 🧠 Attention Offloading

Special optimisation for attention layers that offloads part of the attention computation to another GPU. Two strategies are supported.

#### 1. Batch Offload

Splits attention along the batch dimension across GPUs. Suited to large batches.

```python
# Basic usage
model.attention_offload_by_batch(
    layer_id=9,
    offload_device='cuda:1',
    split_ratio=0.5,
    enable_autotune=False
)

# With adaptive tuning
model.attention_offload_by_batch(
    layer_id=9,
    offload_device='cuda:1',
    split_ratio=0.5,
    enable_autotune=True
)
```

#### 2. KV Head Split

Places some of the K/V heads on another GPU. Suited to multi-head attention.

```python
# Basic usage (None = even split)
model.attention_offload_by_kv_head(
    layer_id=9,
    offload_device='cuda:1',
    split_kv_head_idx=None,
    enable_autotune=False
)

# Choose which heads live on the offload device
model.attention_offload_by_kv_head(
    layer_id=9,
    offload_device='cuda:1',
    split_kv_head_idx=[0, 1, 2],
    enable_autotune=True
)
```

**How it works:**
- **Batch Offload**: the input batch is divided by ratio between two GPUs that compute attention in parallel
- **KV Head Split**: the K and V tensors are split along the head dimension, reducing per-GPU memory usage

## 💡 Usage Examples

### Basic Inference

```python
import os
from cocoscale import LLM, SamplingParams
from transformers import AutoTokenizer

# Load the model
model_path = os.path.expanduser("~/huggingface/Qwen3-0.6B")
tokenizer = AutoTokenizer.from_pretrained(model_path)
llm = LLM(model_path, enforce_eager=True, tensor_parallel_size=1)

# Prepare inputs
prompts = [
    "Hello, how are you?",
    "What is machine learning?"
]

# Apply the chat template
formatted_prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )
    for prompt in prompts
]

# Generate
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
outputs = llm.generate(formatted_prompts, sampling_params)

for prompt, output in zip(prompts, outputs):
    print(f"Prompt: {prompt}")
    print(f"Answer: {output['text']}\n")
```

### Advanced Optimisation Setup

```python
import os
from cocoscale import LLM, SamplingParams

# Enable debug logs
os.environ['COCOSCALE_REPLICA_LOG'] = '1'
os.environ['COCOSCALE_ATTN_OFFLOAD_LOG'] = '1'

llm = LLM(model_path, enforce_eager=True)
model = llm.model_runner.model.model

# Option 1: layer distribution (solves memory problems)
model.set_layer_device_distribution({
    0: 'cuda:0',    # first layers on GPU 0
    12: 'cuda:1',   # middle layers on GPU 1
    20: 'cuda:2'    # last layers on GPU 2
})

# Option 2: layer replication (raises throughput)
model.replicate_layer_to_device(9, 'cuda:1', split_ratio=0.5)
model.enable_replication_autotune(9, beta=0.3, min_ratio=0.2, max_ratio=0.8)

# Option 3: attention offloading
model.attention_offload_by_batch(9, 'cuda:1', split_ratio=0.5, enable_autotune=True)
model.attention_offload_by_kv_head(10, 'cuda:2', split_kv_head_idx=None, enable_autotune=True)

# Option 4: combined (recommended)
model.set_layer_device_distribution({15: 'cuda:1'})
model.replicate_layer_to_device(9, 'cuda:2', split_ratio=0.5)
model.attention_offload_by_batch(11, 'cuda:3', split_ratio=0.5)

# Run inference
sampling_params = SamplingParams(temperature=0.7, max_tokens=100)
outputs = llm.generate(prompts, sampling_params)
```

### Best Practices

1. **Find the bottleneck layers**: monitor per-layer timing with `COCOSCALE_DEBUG=1`; usually attention and large MLP layers
2. **Pick a different GPU for replicas**: avoid memory contention with the original layer
3. **Watch the logs**: compare `time_a` and `time_b` to check the load is balanced
4. **Where it helps most**: prefill, and larger batches
5. **Memory**: choose `gpu_memory_utilization` carefully to avoid OOM

## 📚 API Reference

### Layer Device Management

| Method | Parameters | Description |
|--------|------------|-------------|
| `move_layer_to_device(layer_id, device)` | `layer_id: int`<br>`device: str\|torch.device` | Move a layer to the target device |
| `set_layer_device_distribution(layer_device_map)` | `layer_device_map: dict[int, str]` | Set the layer → device map in bulk |
| `get_layer_device(layer_id)` | `layer_id: int` | Query the current device of a layer |

### Layer Replication

| Method | Parameters | Description |
|--------|------------|-------------|
| `replicate_layer_to_device(layer_id, device, split_ratio=0.5)` | `layer_id: int`<br>`device: str`<br>`split_ratio: float` | Create a replica of a layer and set the split ratio |
| `enable_replication_autotune(layer_id, beta=0.3, min_ratio=0.1, max_ratio=0.9)` | `layer_id: int`<br>`beta: float`<br>`min_ratio: float`<br>`max_ratio: float` | Enable adaptive tuning |
| `update_replication_split_ratio(layer_id, split_ratio)` | `layer_id: int`<br>`split_ratio: float` | Set the split ratio manually |
| `clear_layer_replication(layer_id=None)` | `layer_id: int\|None` | Clear replication settings |
| `disable_replication_autotune(layer_id)` | `layer_id: int` | Disable adaptive tuning |

### Attention Offloading

| Method | Parameters | Description |
|--------|------------|-------------|
| `attention_offload_by_batch(layer_id, offload_device, split_ratio=0.5, enable_autotune=False)` | `layer_id: int`<br>`offload_device: str`<br>`split_ratio: float`<br>`enable_autotune: bool` | Offload attention along the batch dimension |
| `attention_offload_by_kv_head(layer_id, offload_device, split_kv_head_idx=None, enable_autotune=False)` | `layer_id: int`<br>`offload_device: str`<br>`split_kv_head_idx: list\|None`<br>`enable_autotune: bool` | Offload attention along the KV-head dimension |
| `clear_attention_offload(layer_id)` | `layer_id: int` | Clear attention offload settings |

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `COCOSCALE_DEBUG` | Enable debug logs | `0` |
| `COCOSCALE_REPLICA_LOG` | Enable layer replication logs | `0` |
| `COCOSCALE_ATTN_OFFLOAD_LOG` | Enable attention offload logs | `0` |

## ⚠️ Notes

- **Memory overhead**: layer replication consumes extra GPU memory
- **KV cache synchronisation**: the decode phase incurs a synchronisation cost
- **Device choice**: replicas must live on a different GPU to have any effect
- **Batch size**: larger batches benefit more from parallelism
- **Attention offloading**: applies to attention layers only and needs at least two GPUs
- **Debug logs**: set `COCOSCALE_ATTN_OFFLOAD_LOG=1` for verbose logs

## 🏗️ Project Structure

```
CoCoScale/
├── cocoscale/                     # Core engine (Python package)
│   ├── __init__.py                # LLM / SamplingParams entry points
│   ├── config.py                  # Configuration
│   ├── llm.py                     # High-level LLM interface
│   ├── sampling_params.py         # Sampling parameters
│   ├── engine/                    # Inference engine
│   │   ├── async_llm_engine.py    # Async engine
│   │   ├── block_manager.py       # KV block manager
│   │   ├── llm_engine.py          # Main engine
│   │   ├── model_runner.py        # Model runner (incl. layer replication / DP paths)
│   │   ├── scheduler.py           # Scheduler
│   │   └── sequence.py            # Sequence management
│   ├── layers/                    # Operator layers
│   ├── models/                    # LLaMA / OPT / Qwen3 / Qwen3-MoE
│   ├── utils/                     # Context management, model loading
│   └── entrypoints/
│       └── openai_api_server.py   # OpenAI-compatible API server (`cocoscale` command)
├── examples/                      # Usage examples
├── tests/                         # GPU integration / parity tests
├── docs/                          # Analysis notes
├── pyproject.toml
├── LICENSE
├── README.md                      # English
└── README.zh-CN.md                # 简体中文
```

## 🤝 Contributing

Contributions of all kinds are welcome!

### How to Contribute

1. **Report issues**: open a GitHub issue for bugs or feature requests
2. **Submit code**: fork the project and open a pull request
3. **Improve the docs**: README, comments or examples
4. **Optimise performance**: inference speed or memory usage

### Development Setup

```bash
git clone https://github.com/CyanScholar/CoCoScale.git
cd CoCoScale

# Install in editable mode
pip install -e .

# Run the examples
python examples/basic_inference.py
python examples/api_async.py
```

## 📚 References

- [nanovllm](https://github.com/GeeeekExplorer/nanovllm) — a lightweight vLLM implementation
- [vLLM](https://github.com/vllm-project/vllm) — high-throughput LLM inference engine
- [Mooncake](https://github.com/kvcache-ai/Mooncake) — KV Cache optimisation
- [OpenAI API](https://platform.openai.com/docs/api-reference) — OpenAI API specification
- [FastAPI](https://fastapi.tiangolo.com/) — modern web framework for Python
- [AsyncOpenAI](https://github.com/openai/openai-python#async-usage) — asynchronous OpenAI client

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

---

<div align="center">

**⭐ If this project helps you, please give it a Star!**

[GitHub](https://github.com/CyanScholar/CoCoScale) • [Issues](https://github.com/CyanScholar/CoCoScale/issues) • [Pull Requests](https://github.com/CyanScholar/CoCoScale/pulls)

</div>
