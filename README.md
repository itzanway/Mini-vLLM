# mini-vLLM

A small, readable LLM inference engine that follows the anatomy of
[vLLM](https://github.com/vllm-project/vllm): continuous batching, a paged KV
cache with automatic prefix caching, and an OpenAI-compatible API server —
in about 3,000 lines of Python.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-OpenAI--compatible-009688?style=flat&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

It is meant for learning how a production inference engine is put together.
Every component has the same name and the same job as its counterpart in
vLLM, so once you have read this code base you can find your way around the
real one.

```bash
pip install -e .
mini-vllm serve gpt2
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
print(client.completions.create(model="gpt2", prompt="Hello, my name is", max_tokens=32).choices[0].text)
```

## What it does

| Feature | How |
|---|---|
| **Continuous batching** | The scheduler rebuilds the batch on every step. A new request joins on the next step, a finished one frees its slot immediately. |
| **Paged KV cache** | Keys and values live in a fixed pool of blocks. A sequence owns a list of block ids (its block table) instead of a contiguous tensor, so nothing is ever concatenated, re-allocated or reserved in advance. |
| **Automatic prefix caching** | Full blocks are registered under a chained hash of their tokens. A request whose prompt starts the same way re-uses them, reference counted, and skips that part of the prefill. |
| **Chunked prefill** | A per-step token budget splits long prompts across steps so they cannot stall the sequences that are decoding. |
| **Preemption** | When the KV cache is full, the most recently admitted request gives its blocks back and is recomputed later. |
| **Own model code** | GPT-2 and Llama-family models (TinyLlama, SmolLM2, …) are re-implemented on top of the paged cache. Transformers is only used to read weights and tokenize; its `forward()` and `generate()` are never called. |
| **Sampling** | Per-request temperature, top-k, top-p, repetition / presence / frequency penalties, seed, stop strings, stop token ids and logprobs, applied to the whole batch at once. |
| **OpenAI-compatible server** | `/v1/completions` and `/v1/chat/completions` with SSE streaming, usage, and abort on client disconnect. Works with the official `openai` client. |
| **Observability** | Prometheus `/metrics`, a JSON `/stats` endpoint and a live React dashboard. |

## Anatomy

A request travels through the same stages as in vLLM:

```
                         ┌──────────────────── frontend (asyncio) ───────────────────┐
 HTTP ─▶ api_server ───▶ │ AsyncLLM.generate()                                       │
                         │   Processor            text ─▶ token ids, validation      │
                         │   OutputProcessor      token ids ─▶ text, stop strings    │
                         └────────────┬──────────────────────────────▲───────────────┘
                              EngineCoreRequest               EngineCoreOutput
                         ┌────────────▼──────────────────────────────┴───────────────┐
                         │ EngineCore.step()            (dedicated engine thread)    │
                         │                                                           │
                         │   Scheduler.schedule()       who runs, how many tokens    │
                         │     └─ KVCacheManager        block tables, prefix cache   │
                         │   ModelRunner.execute_model()                             │
                         │     ├─ model.forward()       GPT-2 / Llama                │
                         │     │    └─ paged_attention  writes + reads the KV pool   │
                         │     └─ Sampler               one token per sequence       │
                         │   Scheduler.update_from_output()   stop checks, free      │
                         └───────────────────────────────────────────────────────────┘
```

| mini-vLLM | vLLM counterpart | Role |
|---|---|---|
| [`entrypoints/openai/api_server.py`](mini_vllm/entrypoints/openai/api_server.py) | `vllm/entrypoints/openai` | HTTP API, SSE streaming |
| [`entrypoints/llm.py`](mini_vllm/entrypoints/llm.py) | `vllm.LLM` | Offline batch inference |
| [`engine/async_llm.py`](mini_vllm/engine/async_llm.py) | `vllm.v1.engine.AsyncLLM` | Async frontend, one output stream per request |
| [`engine/processor.py`](mini_vllm/engine/processor.py) | `Processor` | Tokenize and validate inputs |
| [`engine/output_processor.py`](mini_vllm/engine/output_processor.py), [`detokenizer.py`](mini_vllm/engine/detokenizer.py) | `OutputProcessor`, `IncrementalDetokenizer` | Incremental detokenization, stop strings |
| [`engine/core.py`](mini_vllm/engine/core.py) | `EngineCore` | The `schedule → execute → update` loop |
| [`core/scheduler.py`](mini_vllm/core/scheduler.py) | `vllm.v1.core.sched.Scheduler` | Continuous batching, chunked prefill, preemption |
| [`core/kv_cache_manager.py`](mini_vllm/core/kv_cache_manager.py) | `KVCacheManager`, `BlockPool` | Block allocation, prefix-cache hashing and eviction |
| [`worker/model_runner.py`](mini_vllm/worker/model_runner.py) | `GPUModelRunner` | Builds the batch tensors, runs the model |
| [`worker/kv_cache.py`](mini_vllm/worker/kv_cache.py) | PagedAttention backend | The KV pool and the attention that reads it |
| [`models/`](mini_vllm/models) | `vllm/model_executor/models` | Model implementations |
| [`sampling/sampler.py`](mini_vllm/sampling/sampler.py) | `Sampler` | Batched sampling |
| [`sampling_params.py`](mini_vllm/sampling_params.py), [`outputs.py`](mini_vllm/outputs.py) | `SamplingParams`, `RequestOutput` | Public data types |

### One engine step

```python
def step(self):
    scheduler_output = self.scheduler.schedule()                    # 1. plan
    sampled = self.model_runner.execute_model(scheduler_output)     # 2. run
    return self.scheduler.update_from_output(scheduler_output, sampled)  # 3. book-keep
```

1. **Schedule.** Running requests first, oldest first: each needs one token
   (decode) or the rest of its prompt (prefill), limited by the step's token
   budget. Every scheduled token needs a KV slot; if the pool is exhausted the
   newest running request is preempted. Whatever budget remains admits
   waiting requests, after looking up their prompt in the prefix cache.
2. **Execute.** Decoding sequences (one token each) and prefilling sequences
   (many tokens) run as two padded batches. Each layer writes the new keys
   and values into the slots chosen by the scheduler, gathers every
   sequence's context through its block table, and attends. Only the last
   position of each finished sequence goes through the LM head and sampler.
3. **Update.** Advance the token counters, register blocks that just became
   full in the prefix cache, check the stop conditions, release the blocks of
   finished requests.

### The paged KV cache

```
pool (per layer):   [num_blocks, block_size, kv_heads, head_dim]

request A  block table [7, 2, 9]     token p lives in block table[p // 16],
request B  block table [7, 2, 4]     slot p % 16
                        └──┴── shared prefix (ref count 2), computed once
```

Because attention is causal, the keys and values of a token depend only on
the tokens before it. A full block is therefore identified by
`sha256(hash of the previous block + its token ids)`. Blocks whose reference
count drops to zero stay cached and are evicted lazily, least recently freed
first, only when memory is actually needed.

## Getting started

Requirements: Python 3.10+, PyTorch 2.2+, Transformers 4.56+ (developed and
tested on CPU with PyTorch 2.16 and Transformers 5.27). A CUDA GPU is used
automatically when available.

```bash
git clone https://github.com/itzanway/Mini-vLLM && cd Mini-vLLM
pip install -e ".[dev]"

# Offline batch inference
python examples/offline_inference.py
python examples/offline_inference.py --model HuggingFaceTB/SmolLM2-135M-Instruct --chat

# API server
mini-vllm serve gpt2                                   # text completions
mini-vllm serve HuggingFaceTB/SmolLM2-360M-Instruct    # chat model
mini-vllm serve TinyLlama/TinyLlama-1.1B-Chat-v1.0     # needs ~3 GB, GPU recommended
```

Supported architectures: `gpt2` (gpt2, distilgpt2, gpt2-medium, …) and `llama`
(TinyLlama, SmolLM / SmolLM2, Llama 2 / 3, …). Any other model type is
rejected at start-up with a clear message.

### Python API

```python
from mini_vllm import LLM, SamplingParams

llm = LLM("gpt2", max_num_seqs=8)
outputs = llm.generate(
    ["The future of AI inference is", "Continuous batching works by"],
    SamplingParams(max_tokens=64, temperature=0.8, top_p=0.95),
)
for output in outputs:
    print(output.text)
```

### HTTP API

| Method | Path | |
|---|---|---|
| `POST` | `/v1/completions` | Text completion. `prompt` may be a string, a list of strings or token ids. |
| `POST` | `/v1/chat/completions` | Chat completion (the model needs a chat template). |
| `GET` | `/v1/models` | The served model. |
| `POST` | `/tokenize`, `/detokenize` | Tokenizer access. |
| `GET` | `/` | The dashboard if built, otherwise a landing page. `/docs` has the interactive API reference. |
| `GET` | `/health` | Liveness; 503 if the engine has crashed. |
| `GET` | `/metrics` | Prometheus metrics. |
| `GET` | `/stats` | The same numbers as JSON (used by the dashboard). |

```bash
curl -N http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt2", "prompt": "Continuous batching works by", "max_tokens": 64, "stream": true}'
```

Besides the OpenAI fields (`max_tokens`, `temperature`, `top_p`, `stop`,
`seed`, `logprobs`, `presence_penalty`, `frequency_penalty`, `stream`,
`stream_options`), requests accept vLLM's extras `top_k`,
`repetition_penalty`, `stop_token_ids`, `ignore_eos` and
`skip_special_tokens`. Not supported: `n > 1`, `echo`, tool calls, structured
output.

### Server options

```
mini-vllm serve [model]
  --host, --port                  default 0.0.0.0:8000
  --api-key KEY                   require "Authorization: Bearer KEY" on /v1
  --served-model-name NAME        model name exposed by the API
  --device, --dtype               default auto (CUDA + float16 when available)
  --max-model-len N               context length (default: the model's maximum)
  --max-num-seqs N                sequences decoded concurrently (default 8)
  --max-num-batched-tokens N      token budget of one step (default 2048)
  --block-size N                  tokens per KV block (default 16)
  --num-kv-blocks N               KV cache size (default: automatic)
  --gpu-memory-utilization F      CUDA: share of GPU memory to use (default 0.9)
  --no-enable-prefix-caching
  --seed N
```

### Dashboard

```bash
cd frontend && npm install && npm run build   # then restart the server
```

Once built, the server shows the dashboard at its root,
`http://localhost:8000/` (without a build, that page lists the API
endpoints instead). For frontend development, `npm run dev` serves it with hot
reload on `http://localhost:3000`.

- **Playground**: chat or text completion (picked from the served model),
  sampling controls, a Stop button that aborts the request server-side, and
  per-response stats (tokens, time to first token, tokens/s, prefix-cache hits).
- **Engine panel**: throughput and running/waiting charts over the last
  minute, batch slots, KV cache usage, prefix-cache hit rate and counters.
- **Load generator**: sends a burst of 4-32 concurrent requests so you can
  watch continuous batching fill the slots and drain the queue.

Light and dark themes; the dev server proxies API calls to `localhost:8000`
(override with `BACKEND_URL`).

### Docker

```bash
docker compose up --build                                   # CPU, GPT-2
MODEL=HuggingFaceTB/SmolLM2-360M-Instruct docker compose up --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build   # NVIDIA GPU
```

Dashboard on `http://localhost:3000`, API on `http://localhost:8000/v1`.

## Benchmark

`benchmarks/benchmark_throughput.py` runs the same requests through the same
engine with different `max_num_seqs`, so the only variable is batching.

```
$ python benchmarks/benchmark_throughput.py --model gpt2 --num-prompts 8 --max-tokens 32 --batch-sizes 1 4 8
max_num_seqs   seconds  tokens/s  speedup
           1     10.70      23.9    1.00x
           4      5.44      47.0    1.97x
           8      3.89      65.8    2.75x
```

GPT-2 on a 12-core CPU (6 PyTorch threads) that was busy with other work, so
treat the absolute numbers as a rough guide; all three runs produced
identical text. On a GPU, where a batch costs little more than a single
sequence, the gain from batching should be considerably larger (not measured here).

The numbers of the previous version of this project are kept in
[`docs/legacy_results_2026-04.txt`](docs/legacy_results_2026-04.txt).

## Tests

```bash
pytest          # no network or GPU needed, takes seconds
ruff check .
```

The suite builds tiny randomly initialised GPT-2 and Llama models and checks
the engine against Hugging Face Transformers as ground truth:

- the re-implemented models reproduce the reference logits, including when a
  sequence is fed in arbitrary chunks through the paged KV cache;
- whatever the scheduler does — batching requests of different lengths that
  arrive at different times, chunked prefill, preemption, prefix-cache hits,
  cache eviction — every request gets exactly the tokens the reference
  model generates for it on its own;
- every block returns to the pool after requests finish, abort or disconnect;
- the OpenAI API behaves as documented (streaming, usage, logprobs, stop
  strings, errors, auth).

## Limitations

This is a teaching implementation. Compared to vLLM:

- Paged attention is plain PyTorch: each step gathers a sequence's context
  from the block pool (a copy) instead of running a custom kernel that
  attends over the blocks in place. Memory management is the same; raw speed
  is not.
- Two architectures, one device, no quantization, no multi-GPU.
- The engine runs in a thread of the server process rather than in a
  separate process.
- No beam search, `n > 1`, tool calling, structured output or multimodal
  inputs.

## License

MIT
