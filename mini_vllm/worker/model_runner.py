"""Turns a scheduling decision into tensors, runs the model, samples.

This is the only place that touches the model weights and the KV cache
tensors (vLLM's ``GPUModelRunner``).
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

import torch

from mini_vllm.config import EngineConfig
from mini_vllm.core.scheduler import SampledToken, ScheduledRequest, SchedulerOutput
from mini_vllm.models import load_hf_model
from mini_vllm.sampling.sampler import Sampler
from mini_vllm.worker.kv_cache import AttentionMetadata, KVCache

logger = logging.getLogger(__name__)

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

# On CPU the KV cache defaults to enough room for ``max_num_seqs`` full
# contexts, but never more than this.
_CPU_KV_CACHE_LIMIT_BYTES = 1 << 30


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    if name not in _DTYPES:
        raise ValueError(f"unknown dtype {name!r}; choose from {sorted(_DTYPES)}")
    return _DTYPES[name]


class ModelRunner:
    def __init__(
        self,
        config: EngineConfig,
        model: Optional[torch.nn.Module] = None,
        hf_config: Optional[object] = None,
    ) -> None:
        """``model`` / ``hf_config`` can be injected (tests, custom weights);
        otherwise ``config.model`` is loaded from Hugging Face."""
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = resolve_dtype(config.dtype, self.device)

        if model is None:
            logger.info("Loading %s (%s, %s)", config.model, self.device, self.dtype)
            model, hf_config = load_hf_model(config.model, self.dtype)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.hf_config = hf_config

        self.max_model_len = config.max_model_len or self.model.max_model_len
        if self.max_model_len > self.model.max_model_len:
            raise ValueError(
                f"max_model_len={self.max_model_len} exceeds what the model "
                f"supports ({self.model.max_model_len})"
            )

        self.block_size = config.block_size
        num_blocks = self._resolve_num_kv_blocks()
        self.kv_cache = KVCache(
            num_layers=self.model.num_layers,
            num_blocks=num_blocks,
            block_size=self.block_size,
            num_kv_heads=self.model.num_kv_heads,
            head_dim=self.model.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        logger.info(
            "KV cache: %d blocks x %d tokens = %d token slots (%.0f MiB)",
            num_blocks,
            self.block_size,
            num_blocks * self.block_size,
            self.kv_cache.nbytes / 2**20,
        )
        self.sampler = Sampler(seed=config.seed)

    # ------------------------------------------------------------------ setup

    @property
    def num_kv_blocks(self) -> int:
        return self.kv_cache.num_blocks

    @property
    def eos_token_ids(self) -> set[int]:
        eos = getattr(self.hf_config, "eos_token_id", None)
        if eos is None:
            return set()
        return set(eos) if isinstance(eos, Iterable) else {eos}

    def _resolve_num_kv_blocks(self) -> int:
        config, model = self.config, self.model
        block_bytes = KVCache.block_bytes(
            model.num_layers, self.block_size, model.num_kv_heads, model.head_dim, self.dtype
        )
        # One sequence of maximum length must always fit, otherwise a request
        # could never finish no matter how much the scheduler preempts.
        min_blocks = -(-self.max_model_len // self.block_size)
        full_load = config.max_num_seqs * min_blocks

        if config.num_kv_blocks is not None:
            num_blocks = config.num_kv_blocks
        elif self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            budget = int(total * config.gpu_memory_utilization) - (total - free)
            # Beyond every running sequence being full, extra blocks only
            # serve the prefix cache: no need to grab the whole GPU for that.
            num_blocks = min(max(budget, 0) // block_bytes, 2 * full_load)
        else:
            num_blocks = max(min(full_load, _CPU_KV_CACHE_LIMIT_BYTES // block_bytes), min_blocks)

        if num_blocks < min_blocks:
            raise ValueError(
                f"The KV cache has room for {num_blocks * self.block_size} tokens, "
                f"less than max_model_len={self.max_model_len}. Lower "
                "--max-model-len or give the KV cache more memory "
                "(--num-kv-blocks / --gpu-memory-utilization)."
            )
        return num_blocks

    # ---------------------------------------------------------------- execute

    @torch.inference_mode()
    def execute_model(self, scheduler_output: SchedulerOutput) -> dict[str, SampledToken]:
        """Run one step. Returns the sampled token of every request whose
        sequence was processed to its end."""
        # Decoding sequences feed one token each, prefilling ones feed many.
        # Running them as two batches avoids padding every decode row to the
        # length of the longest prompt chunk.
        decodes = [s for s in scheduler_output.scheduled if s.num_new_tokens == 1]
        prefills = [s for s in scheduler_output.scheduled if s.num_new_tokens > 1]

        hidden_states, requests = [], []
        for group in (decodes, prefills):
            if not group:
                continue
            hidden = self._forward(group)  # (B, L, hidden)
            for row, item in enumerate(group):
                if item.needs_sampling:
                    hidden_states.append(hidden[row, item.num_new_tokens - 1])
                    requests.append(item.request)

        if not requests:
            return {}
        logits = self.model.compute_logits(torch.stack(hidden_states))
        sampled = self.sampler(logits, requests)
        return {r.request_id: token for r, token in zip(requests, sampled)}

    def _forward(self, group: list[ScheduledRequest]) -> torch.Tensor:
        device, bs = self.device, self.block_size
        batch = len(group)
        max_new = max(item.num_new_tokens for item in group)
        table_len = max(
            -(-(item.request.num_computed_tokens + item.num_new_tokens) // bs) for item in group
        )

        input_ids = torch.zeros((batch, max_new), dtype=torch.long)
        num_new = torch.empty(batch, dtype=torch.long)
        start = torch.empty(batch, dtype=torch.long)
        block_tables = torch.zeros((batch, table_len), dtype=torch.long)
        for row, item in enumerate(group):
            request, n = item.request, item.num_new_tokens
            first = request.num_computed_tokens
            input_ids[row, :n] = torch.tensor(request.all_token_ids[first : first + n])
            num_new[row], start[row] = n, first
            num_blocks = -(-(first + n) // bs)
            block_tables[row, :num_blocks] = torch.tensor(request.block_ids[:num_blocks])

        input_ids = input_ids.to(device)
        block_tables = block_tables.to(device)
        offsets = torch.arange(max_new, device=device)[None, :]
        valid = offsets < num_new.to(device)[:, None]  # (B, L)
        # Absolute position of every new token. Padding gets position 0 so it
        # attends to *something* (token 0) instead of producing NaNs; its
        # output is never used.
        positions = (start.to(device)[:, None] + offsets) * valid

        # Where each real token's K/V is stored.
        write_blocks = block_tables.gather(1, positions // bs)[valid]
        write_offsets = (positions % bs)[valid]

        # Token at position p sees context slots 0..p. That covers causality,
        # the unwritten tail of the last block and the padded table entries.
        context = torch.arange(table_len * bs, device=device)
        attn_mask = (context[None, None, :] <= positions[:, :, None])[:, None]

        meta = AttentionMetadata(
            block_tables=block_tables,
            valid=valid,
            write_blocks=write_blocks,
            write_offsets=write_offsets,
            attn_mask=attn_mask,
        )
        return self.model(input_ids, positions, self.kv_cache, meta)
