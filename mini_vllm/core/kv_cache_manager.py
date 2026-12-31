"""Logical side of the paged KV cache.

The KV cache is a fixed pool of equally sized *blocks* (``block_size`` token
slots each). This manager only does bookkeeping -- which request owns which
physical block -- while the tensors themselves live in
:class:`mini_vllm.worker.kv_cache.KVCache`. A request's ordered list of block
ids is its *block table*: logical token position ``p`` lives in physical block
``block_ids[p // block_size]`` at slot ``p % block_size``.

Because memory is handed out block by block, a sequence never needs a
contiguous region and never reserves space for tokens it has not produced yet:
this is the idea behind PagedAttention.

Automatic prefix caching
------------------------
With causal attention, the K/V of a token depend only on the tokens before
it. A *full* block is therefore identified by the chained hash of every token
up to and including it. Full blocks are registered under that hash; a new
request whose prompt starts with the same tokens re-uses the blocks
(reference counted) instead of recomputing them. Blocks whose reference count
drops to zero stay in the hash table and are evicted lazily, least recently
freed first, only when their memory is needed.
"""

from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict
from typing import Optional, Sequence

from mini_vllm.request import Request


class KVCacheManager:
    def __init__(
        self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self._ref_cnt = [0] * num_blocks
        self._block_hash: list[Optional[bytes]] = [None] * num_blocks
        # Blocks nobody references, in eviction order (front is taken first).
        self._free: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))
        # hash of a full block -> physical block holding it
        self._cached: dict[bytes, int] = {}

        self.prefix_cache_queries = 0  # tokens looked up
        self.prefix_cache_hits = 0  # tokens served from the cache
        self.num_evictions = 0

    # ------------------------------------------------------------------ stats

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def usage(self) -> float:
        """Share of blocks referenced by a live request (0.0 - 1.0)."""
        return 1.0 - len(self._free) / self.num_blocks

    @property
    def num_cached_blocks(self) -> int:
        return len(self._cached)

    # --------------------------------------------------------- prefix caching

    def _extend_hashes(self, request: Request, num_blocks: int) -> None:
        hashes = request.block_hashes
        bs = self.block_size
        tokens = request.all_token_ids
        while len(hashes) < num_blocks:
            i = len(hashes)
            parent = hashes[-1] if hashes else b""
            chunk = array("q", tokens[i * bs : (i + 1) * bs]).tobytes()
            hashes.append(hashlib.sha256(parent + chunk).digest())

    def get_computed_blocks(self, request: Request) -> list[int]:
        """Longest run of cached blocks that matches the start of ``request``.

        At least one token is always left uncached, because the model has to
        run on something to produce the logits for the next token.
        """
        if not self.enable_prefix_caching:
            return []
        max_blocks = (request.num_tokens - 1) // self.block_size
        self._extend_hashes(request, max_blocks)
        blocks: list[int] = []
        for block_hash in request.block_hashes[:max_blocks]:
            block_id = self._cached.get(block_hash)
            if block_id is None:
                break
            blocks.append(block_id)
        return blocks

    def cache_full_blocks(self, request: Request) -> None:
        """Register the blocks of ``request`` that have just become full."""
        if not self.enable_prefix_caching:
            return
        num_full = request.num_computed_tokens // self.block_size
        if num_full <= request.num_hashed_blocks:
            return
        self._extend_hashes(request, num_full)
        for i in range(request.num_hashed_blocks, num_full):
            block_hash = request.block_hashes[i]
            block_id = request.block_ids[i]
            if block_hash not in self._cached and self._block_hash[block_id] is None:
                self._cached[block_hash] = block_id
                self._block_hash[block_id] = block_hash
        request.num_hashed_blocks = num_full

    def reset_prefix_cache(self) -> None:
        self._cached.clear()
        self._block_hash = [None] * self.num_blocks

    # ------------------------------------------------------------- allocation

    def allocate_slots(
        self,
        request: Request,
        num_tokens: int,
        computed_blocks: Sequence[int] = (),
    ) -> bool:
        """Make sure ``request`` owns enough blocks to hold ``num_tokens``.

        ``computed_blocks`` are prefix-cache hits to adopt first (only valid
        for a request that owns no blocks yet). Returns ``False`` and changes
        nothing if the pool cannot satisfy the request.
        """
        assert not computed_blocks or not request.block_ids
        num_required = -(-num_tokens // self.block_size)
        num_new = max(num_required - len(request.block_ids) - len(computed_blocks), 0)
        # Cache hits nobody references still sit in the free queue; adopting
        # them takes them out of it.
        hits_in_free = sum(1 for b in computed_blocks if self._ref_cnt[b] == 0)
        if num_new > len(self._free) - hits_in_free:
            return False

        for block_id in computed_blocks:
            if self._ref_cnt[block_id] == 0:
                del self._free[block_id]
            self._ref_cnt[block_id] += 1
        request.block_ids.extend(computed_blocks)
        if computed_blocks:
            request.num_hashed_blocks = len(computed_blocks)

        for _ in range(num_new):
            request.block_ids.append(self._pop_free_block())
        return True

    def _pop_free_block(self) -> int:
        block_id, _ = self._free.popitem(last=False)
        block_hash = self._block_hash[block_id]
        if block_hash is not None:  # evict it from the prefix cache
            del self._cached[block_hash]
            self._block_hash[block_id] = None
            self.num_evictions += 1
        self._ref_cnt[block_id] = 1
        return block_id

    def free(self, request: Request) -> None:
        """Release every block of ``request`` (finished, aborted or preempted)."""
        # Reverse order: the tail of a sequence is the least likely part to be
        # shared with a future request, so it should be evicted first.
        for block_id in reversed(request.block_ids):
            self._ref_cnt[block_id] -= 1
            assert self._ref_cnt[block_id] >= 0
            if self._ref_cnt[block_id] == 0:
                self._free[block_id] = None
                if self._block_hash[block_id] is None:
                    # Holds nothing reusable: hand it out before any cached block.
                    self._free.move_to_end(block_id, last=False)
        request.block_ids = []
        request.num_hashed_blocks = 0
        request.num_computed_tokens = 0
