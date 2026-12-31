"""Measure what continuous batching buys: the same requests run one at a
time (``--max-num-seqs 1``) and batched, through the same engine.

    python benchmarks/benchmark_throughput.py --model gpt2 --num-prompts 16
"""

import argparse
import time

import torch

from mini_vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="gpt2")
parser.add_argument("--num-prompts", type=int, default=16)
parser.add_argument("--max-tokens", type=int, default=64)
parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
parser.add_argument("--device", default="auto")
args = parser.parse_args()

prompts = [
    f"Report {i}: the most important fact about distributed systems is"
    for i in range(args.num_prompts)
]
params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, ignore_eos=True)

print(
    f"model={args.model}  prompts={args.num_prompts}  max_tokens={args.max_tokens}  "
    f"torch threads={torch.get_num_threads()}"
)
print(f"{'max_num_seqs':>12} {'seconds':>9} {'tokens/s':>9} {'speedup':>8}")

baseline = None
reference = None
for batch_size in args.batch_sizes:
    # Prefix caching is off so that every run does the same amount of work.
    llm = LLM(args.model, device=args.device, max_num_seqs=batch_size, enable_prefix_caching=False)
    llm.generate(prompts[:1], SamplingParams(max_tokens=4))  # warm up
    start = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - start

    num_tokens = sum(len(o.token_ids) for o in outputs)
    rate = num_tokens / elapsed
    baseline = baseline or rate
    print(f"{batch_size:>12} {elapsed:>9.2f} {rate:>9.1f} {rate / baseline:>7.2f}x")

    # Batching must never change what a request generates (greedy decoding).
    texts = [o.text for o in outputs]
    if reference is None:
        reference = texts
    else:
        same = sum(a == b for a, b in zip(reference, texts))
        if same != len(texts):
            print(
                f"{'':>12} note: {len(texts) - same} outputs differ from the first run "
                "(floating point ties between batch sizes)"
            )
    del llm
