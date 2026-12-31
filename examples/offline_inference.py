"""Offline batch inference with the synchronous ``LLM`` class.

python examples/offline_inference.py
python examples/offline_inference.py --model HuggingFaceTB/SmolLM2-135M-Instruct --chat
"""

import argparse

from mini_vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="gpt2")
parser.add_argument("--chat", action="store_true", help="use the model's chat template")
parser.add_argument("--max-tokens", type=int, default=48)
args = parser.parse_args()

llm = LLM(args.model)
params = SamplingParams(max_tokens=args.max_tokens, temperature=0.8, top_p=0.95, seed=0)

if args.chat:
    questions = ["What is the capital of France?", "Write a haiku about batching."]
    outputs = llm.chat([[{"role": "user", "content": q}] for q in questions], params)
    prompts = questions
else:
    prompts = [
        "The future of AI inference is",
        "Continuous batching works by",
        "Once upon a time, in a data center far away,",
    ]
    # All prompts are submitted together and batched by the scheduler.
    outputs = llm.generate(prompts, params)

for prompt, output in zip(prompts, outputs):
    print(f"\n>>> {prompt}\n{output.text.strip()}")
    print(f"    [{len(output.token_ids)} tokens, finish_reason={output.finish_reason}]")
