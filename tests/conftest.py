"""Shared fixtures. Everything here is built locally with random weights and
a tiny character tokenizer, so the suite needs no network and runs in seconds."""

from __future__ import annotations

import pytest
import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from mini_vllm.config import EngineConfig
from mini_vllm.engine.core import EngineCore
from mini_vllm.models import build_model
from mini_vllm.worker.model_runner import ModelRunner

CHARS = [chr(c) for c in range(32, 127)] + ["\n", "é", "😀"]
SPECIALS = ["<eos>", "<unk>", "<|user|>", "<|assistant|>"]
VOCAB_SIZE = len(CHARS) + len(SPECIALS)
EOS_ID = 0

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {tok: i for i, tok in enumerate(SPECIALS + CHARS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<eos>",
        unk_token="<unk>",
        additional_special_tokens=["<|user|>", "<|assistant|>"],
    )
    fast.chat_template = CHAT_TEMPLATE
    return fast


def tiny_gpt2_config() -> GPT2Config:
    return GPT2Config(
        vocab_size=VOCAB_SIZE,
        n_positions=128,
        n_embd=32,
        n_layer=2,
        n_head=4,
        eos_token_id=EOS_ID,
        bos_token_id=EOS_ID,
    )


def tiny_llama_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        eos_token_id=EOS_ID,
        bos_token_id=EOS_ID,
    )


def make_reference(arch: str):
    """A randomly initialised Hugging Face model: the ground truth."""
    torch.manual_seed(0)
    if arch == "gpt2":
        hf_config = tiny_gpt2_config()
        model = GPT2LMHeadModel(hf_config)
    else:
        hf_config = tiny_llama_config()
        model = LlamaForCausalLM(hf_config)
    return model.eval(), hf_config


def make_core(arch: str = "gpt2", **engine_args) -> tuple[EngineCore, torch.nn.Module]:
    """An EngineCore running our re-implementation with the reference model's
    weights. Returns (core, reference model)."""
    reference, hf_config = make_reference(arch)
    engine_args.setdefault("block_size", 4)
    engine_args.setdefault("device", "cpu")
    config = EngineConfig(model=f"tiny-{arch}", **engine_args)
    model = build_model(hf_config, reference.state_dict())
    runner = ModelRunner(config, model=model, hf_config=hf_config)
    return EngineCore(config, model_runner=runner), reference


@pytest.fixture(scope="session")
def tokenizer():
    return make_tokenizer()


@pytest.fixture(params=["gpt2", "llama"])
def arch(request):
    return request.param
