"""Engine configuration (the equivalent of vLLM's ``VllmConfig`` / engine args)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class EngineConfig:
    # --- model ---
    model: str = "gpt2"
    served_model_name: Optional[str] = None
    device: str = "auto"  # auto | cpu | cuda | cuda:N | mps
    dtype: str = "auto"  # auto | float32 | float16 | bfloat16
    max_model_len: Optional[int] = None  # default: taken from the model config

    # --- scheduler ---
    max_num_seqs: int = 8  # max sequences running concurrently
    max_num_batched_tokens: int = 2048  # token budget of one engine step

    # --- KV cache ---
    block_size: int = 16  # tokens per KV block
    num_kv_blocks: Optional[int] = None  # default: sized automatically
    gpu_memory_utilization: float = 0.9  # CUDA only: share of free memory for KV
    enable_prefix_caching: bool = True

    # --- misc ---
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_num_seqs < 1:
            raise ValueError("max_num_seqs must be >= 1")
        if self.max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be >= 1")
        if self.block_size < 1:
            raise ValueError("block_size must be >= 1")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.num_kv_blocks is not None and self.num_kv_blocks < 1:
            raise ValueError("num_kv_blocks must be >= 1")

    @property
    def model_name(self) -> str:
        return self.served_model_name or self.model
