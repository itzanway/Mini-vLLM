"""Command line: ``mini-vllm serve <model>``."""

from __future__ import annotations

import argparse
import logging

from mini_vllm.config import EngineConfig
from mini_vllm.version import __version__


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mini-vllm", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser(
        "serve",
        help="start the OpenAI-compatible API server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    serve.add_argument(
        "model",
        nargs="?",
        default="gpt2",
        help="Hugging Face model id or local path (GPT-2 or Llama architecture)",
    )
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--api-key",
        default=None,
        help="if set, /v1 endpoints require 'Authorization: Bearer <key>'",
    )
    serve.add_argument(
        "--served-model-name",
        default=None,
        help="model name exposed by the API (default: the model id)",
    )
    serve.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    serve.add_argument(
        "--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"]
    )
    serve.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="context length (default: the model's maximum)",
    )
    serve.add_argument(
        "--max-num-seqs", type=int, default=8, help="maximum sequences decoded concurrently"
    )
    serve.add_argument(
        "--max-num-batched-tokens", type=int, default=2048, help="token budget of one engine step"
    )
    serve.add_argument("--block-size", type=int, default=16, help="tokens per KV cache block")
    serve.add_argument(
        "--num-kv-blocks",
        type=int,
        default=None,
        help="size of the KV cache in blocks (default: automatic)",
    )
    serve.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="CUDA only: share of GPU memory the engine may use",
    )
    serve.add_argument(
        "--no-enable-prefix-caching",
        dest="enable_prefix_caching",
        action="store_false",
        help="disable automatic prefix caching",
    )
    serve.add_argument(
        "--seed", type=int, default=None, help="seed for requests that do not set their own"
    )
    return parser


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    from mini_vllm.engine.async_llm import AsyncLLM
    from mini_vllm.entrypoints.openai.api_server import build_app, find_dashboard_dir

    config = EngineConfig(
        model=args.model,
        served_model_name=args.served_model_name,
        device=args.device,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        block_size=args.block_size,
        num_kv_blocks=args.num_kv_blocks,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=args.enable_prefix_caching,
        seed=args.seed,
    )
    engine = AsyncLLM(config)
    dashboard_dir = find_dashboard_dir()
    app = build_app(engine, api_key=args.api_key, dashboard_dir=dashboard_dir)
    shown_host = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    logging.getLogger("mini_vllm").info(
        "%s at http://%s:%d/  |  API docs at /docs  |  OpenAI API at /v1",
        "Dashboard" if dashboard_dir else "Landing page (dashboard not built)",
        shown_host,
        args.port,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(asctime)s [%(name)s] %(message)s"
    )
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = make_parser().parse_args()
    if args.command == "serve":
        serve(args)


if __name__ == "__main__":
    main()
