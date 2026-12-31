"""Model registry: maps a Hugging Face ``config.model_type`` to the
implementation that runs on the paged KV cache."""

from __future__ import annotations

import torch
import torch.nn as nn

from mini_vllm.models.gpt2 import GPT2LMHeadModel
from mini_vllm.models.llama import LlamaForCausalLM

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "gpt2": GPT2LMHeadModel,
    "llama": LlamaForCausalLM,
}


def build_model(hf_config, state_dict: dict[str, torch.Tensor]) -> nn.Module:
    """Instantiate the mini-vLLM model for ``hf_config`` and load weights
    from a Hugging Face ``state_dict``."""
    model_cls = MODEL_REGISTRY.get(hf_config.model_type)
    if model_cls is None:
        raise ValueError(
            f"Unsupported model type {hf_config.model_type!r}. "
            f"Supported architectures: {sorted(MODEL_REGISTRY)}"
        )
    model = model_cls(hf_config)
    wanted = model.state_dict().keys()
    missing, _ = model.load_state_dict(
        {k: v for k, v in state_dict.items() if k in wanted}, strict=False
    )
    if missing:
        raise ValueError(f"checkpoint is missing weights: {sorted(missing)[:8]}")
    return model.eval()


def load_hf_model(model_name: str, dtype: torch.dtype) -> tuple[nn.Module, object]:
    """Download/load a checkpoint and return ``(model, hf_config)``.

    Transformers is used only as a weight loader: the checkpoint is read into
    a state dict and the reference model is dropped. Its ``forward`` and
    ``generate`` are never called.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    hf_config = AutoConfig.from_pretrained(model_name)
    if hf_config.model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model type {hf_config.model_type!r} for {model_name!r}. "
            f"Supported architectures: {sorted(MODEL_REGISTRY)}"
        )
    reference = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model = build_model(hf_config, reference.state_dict())
    del reference
    return model.to(dtype), hf_config


__all__ = ["MODEL_REGISTRY", "build_model", "load_hf_model"]
