"""Physical side of the paged KV cache, and the attention that reads it.

``KVCache`` is one pre-allocated pool per layer::

    k[layer], v[layer] : (num_blocks, block_size, num_kv_heads, head_dim)

Nothing is ever concatenated or re-allocated while serving. A step writes the
keys/values of the tokens it processes into the slots the scheduler assigned,
then attention gathers each sequence's context back through its block table.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


class KVCache:
    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        shape = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)

    @staticmethod
    def block_bytes(
        num_layers: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> int:
        """Memory one block takes across all layers (keys + values)."""
        itemsize = torch.empty((), dtype=dtype).element_size()
        return 2 * num_layers * block_size * num_kv_heads * head_dim * itemsize

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


@dataclass
class AttentionMetadata:
    """Everything attention needs to know about one batch. Built once per
    forward pass by the model runner and shared by all layers.

    B = sequences in the batch, L = new tokens per sequence (right padded),
    T = context length covered by the block tables (num table blocks * block
    size), N = number of real (non padding) new tokens.
    """

    block_tables: torch.Tensor  # (B, T / block_size) physical block ids
    valid: torch.Tensor  # (B, L) bool, False on padding
    write_blocks: torch.Tensor  # (N,) physical block of every new token
    write_offsets: torch.Tensor  # (N,) slot inside that block
    attn_mask: torch.Tensor  # (B, 1, L, T) bool, True = may attend


def paged_attention(
    q: torch.Tensor,  # (B, num_heads, L, head_dim)
    k_new: torch.Tensor,  # (B, L, num_kv_heads, head_dim)
    v_new: torch.Tensor,  # (B, L, num_kv_heads, head_dim)
    layer: int,
    kv_cache: KVCache,
    meta: AttentionMetadata,
) -> torch.Tensor:
    """Causal self-attention over a paged KV cache. Returns (B, heads, L, D)."""
    k_pool, v_pool = kv_cache.k[layer], kv_cache.v[layer]

    # 1. Store the new tokens' keys/values in their assigned slots.
    k_pool[meta.write_blocks, meta.write_offsets] = k_new[meta.valid]
    v_pool[meta.write_blocks, meta.write_offsets] = v_new[meta.valid]

    # 2. Gather every sequence's context -- cached tokens and the ones just
    #    written -- through its block table. Because blocks are listed in
    #    logical order, index t of the result is token position t.
    batch, table_len = meta.block_tables.shape
    k = k_pool[meta.block_tables]  # (B, blocks, block_size, kv_heads, D)
    v = v_pool[meta.block_tables]
    k = k.view(batch, table_len * kv_cache.block_size, *k.shape[3:]).transpose(1, 2)
    v = v.view(batch, table_len * kv_cache.block_size, *v.shape[3:]).transpose(1, 2)

    # Grouped-query attention: several query heads share one KV head.
    num_rep = q.shape[1] // k.shape[1]
    if num_rep > 1:
        k = k.repeat_interleave(num_rep, dim=1)
        v = v.repeat_interleave(num_rep, dim=1)

    # 3. attn_mask hides future positions, slots of other/unwritten tokens
    #    and padding.
    return F.scaled_dot_product_attention(q, k, v, attn_mask=meta.attn_mask)
