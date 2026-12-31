"""Scheduler and KV cache manager logic, without any model."""

from mini_vllm.core.kv_cache_manager import KVCacheManager
from mini_vllm.core.scheduler import SampledToken, Scheduler
from mini_vllm.request import EngineCoreRequest, Request, RequestStatus
from mini_vllm.sampling_params import SamplingParams


def make_scheduler(num_blocks=64, block_size=4, max_num_seqs=4, budget=1000, **kw):
    kv = KVCacheManager(num_blocks, block_size, kw.pop("prefix_caching", False))
    return Scheduler(kv, max_num_seqs, budget, max_model_len=10_000, **kw)


def add(scheduler, rid, num_prompt_tokens, max_tokens=100, first_token=1):
    prompt = list(range(first_token, first_token + num_prompt_tokens))
    scheduler.add_request(
        EngineCoreRequest(rid, prompt, SamplingParams(max_tokens=max_tokens, ignore_eos=True))
    )


def step(scheduler, token=7):
    out = scheduler.schedule()
    sampled = {s.request.request_id: SampledToken(token) for s in out.scheduled if s.needs_sampling}
    return out, scheduler.update_from_output(out, sampled)


def scheduled(out):
    return [(s.request.request_id, s.num_new_tokens) for s in out.scheduled]


def test_fcfs_admission_up_to_max_num_seqs():
    scheduler = make_scheduler(max_num_seqs=2)
    for rid in "abc":
        add(scheduler, rid, 5, max_tokens=2)
    out, _ = step(scheduler)
    assert scheduled(out) == [("a", 5), ("b", 5)]
    out, outputs = step(scheduler)  # a and b decode their 2nd token and finish
    assert scheduled(out) == [("a", 1), ("b", 1)]
    assert all(o.finish_reason == "length" for o in outputs)
    out, _ = step(scheduler)  # the freed slots are filled right away
    assert scheduled(out) == [("c", 5)]


def test_running_requests_have_priority_over_waiting_ones():
    scheduler = make_scheduler(budget=8)
    add(scheduler, "a", 5)
    step(scheduler)
    add(scheduler, "b", 20)
    out, _ = step(scheduler)
    # a decodes (1 token), b gets what is left of the budget.
    assert scheduled(out) == [("a", 1), ("b", 7)]


def test_long_prompt_is_prefilled_in_chunks():
    scheduler = make_scheduler(budget=8)
    add(scheduler, "a", 20)
    chunks, outputs = [], []
    while not outputs:
        out, outputs = step(scheduler)
        chunks.append(scheduled(out)[0][1])
    assert chunks == [8, 8, 4]  # a token is only sampled after the last chunk
    assert outputs[0].new_token_ids == [7]


def test_preempts_latest_request_when_kv_cache_is_full():
    # 6 blocks of 4 slots. a and b take 3 blocks each (12 prompt tokens).
    scheduler = make_scheduler(num_blocks=6)
    add(scheduler, "a", 12)
    add(scheduler, "b", 12)
    out, _ = step(scheduler)
    assert scheduled(out) == [("a", 12), ("b", 12)]
    assert scheduler.kv_cache_manager.num_free_blocks == 0

    # Both need a 4th block for their 13th token: b (admitted last) is evicted.
    out = scheduler.schedule()
    assert [r.request_id for r in out.preempted] == ["b"]
    assert scheduled(out) == [("a", 1)]
    b = scheduler.requests["b"]
    assert b.status == RequestStatus.PREEMPTED
    assert b.num_computed_tokens == 0 and b.block_ids == []
    assert scheduler.waiting[0] is b
    scheduler.update_from_output(out, {"a": SampledToken(7)})

    # b comes back once a is done and recomputes prompt + its generated token.
    scheduler.finish_requests(["a"])
    out, _ = step(scheduler)
    assert scheduled(out) == [("b", 13)]
    assert b.num_preemptions == 1


def test_waiting_request_is_not_admitted_without_memory():
    scheduler = make_scheduler(num_blocks=4)
    add(scheduler, "a", 12)  # 3 of 4 blocks
    add(scheduler, "b", 12)
    out, _ = step(scheduler)
    assert scheduled(out) == [("a", 12)]
    assert [r.request_id for r in scheduler.waiting] == ["b"]


def test_finish_requests_handles_waiting_running_and_unknown():
    scheduler = make_scheduler(max_num_seqs=1)
    add(scheduler, "a", 5)
    add(scheduler, "b", 5)
    step(scheduler)
    assert scheduler.finish_requests(["b", "a", "nope"]) == ["b", "a"]
    assert not scheduler.has_unfinished_requests()
    assert scheduler.kv_cache_manager.num_free_blocks == 64


# ------------------------------------------------------------ KV cache manager


def make_request(rid, tokens):
    return Request(EngineCoreRequest(rid, list(tokens), SamplingParams()), frozenset())


def compute(kv, request, hits=()):
    """Allocate and 'compute' the whole request."""
    assert kv.allocate_slots(request, request.num_tokens, hits)
    request.num_computed_tokens = request.num_tokens
    kv.cache_full_blocks(request)


def test_allocation_is_all_or_nothing():
    kv = KVCacheManager(num_blocks=3, block_size=4, enable_prefix_caching=False)
    a, b = make_request("a", range(9)), make_request("b", range(5))
    assert kv.allocate_slots(a, 5)
    assert len(a.block_ids) == 2
    assert kv.allocate_slots(a, 8)  # still fits in 2 blocks
    assert len(a.block_ids) == 2
    assert not kv.allocate_slots(b, 5)  # needs 2, only 1 free
    assert b.block_ids == [] and kv.num_free_blocks == 1
    kv.free(a)
    assert kv.num_free_blocks == 3 and kv.usage == 0.0


def test_prefix_cache_hit_shares_blocks_by_reference():
    kv = KVCacheManager(num_blocks=8, block_size=4)
    a = make_request("a", range(10))  # 2 full blocks + 2 tokens
    compute(kv, a)
    assert kv.num_cached_blocks == 2

    b = make_request("b", list(range(8)) + [99, 98])
    hits = kv.get_computed_blocks(b)
    assert hits == a.block_ids[:2]
    compute(kv, b, hits)
    assert b.block_ids[:2] == a.block_ids[:2] and b.block_ids[2] != a.block_ids[2]

    kv.free(a)  # shared blocks stay referenced by b
    assert kv.num_free_blocks == 8 - 3
    kv.free(b)
    assert kv.num_free_blocks == 8
    # ... and remain cached after everybody is gone.
    assert kv.get_computed_blocks(make_request("c", range(10))) == hits


def test_prefix_cache_needs_identical_history():
    kv = KVCacheManager(num_blocks=8, block_size=4)
    compute(kv, make_request("a", range(12)))
    # Same second block, different first block: nothing may be reused.
    assert kv.get_computed_blocks(make_request("b", [50, 51, 52, 53, 4, 5, 6, 7, 8])) == []
    # First block matches, second differs.
    assert len(kv.get_computed_blocks(make_request("c", [0, 1, 2, 3, 9, 9, 9, 9, 9]))) == 1


def test_prefix_cache_always_leaves_one_token_to_compute():
    kv = KVCacheManager(num_blocks=8, block_size=4)
    compute(kv, make_request("a", range(8)))
    # An identical 8-token prompt may only take the first block.
    assert len(kv.get_computed_blocks(make_request("b", range(8)))) == 1
    assert len(kv.get_computed_blocks(make_request("c", range(9)))) == 2


def test_unreferenced_cached_blocks_are_evicted_last_and_lazily():
    kv = KVCacheManager(num_blocks=4, block_size=4)
    a = make_request("a", range(8))
    compute(kv, a)
    cached = list(a.block_ids)
    kv.free(a)
    assert kv.num_free_blocks == 4 and kv.num_cached_blocks == 2

    # Fresh blocks are handed out before cached ones...
    b = make_request("b", range(100, 108))
    assert kv.allocate_slots(b, 8)
    assert not set(b.block_ids) & set(cached)
    assert kv.num_cached_blocks == 2 and kv.num_evictions == 0
    # ... and the tail of the cached chain goes before its head.
    c = make_request("c", range(200, 204))
    assert kv.allocate_slots(c, 4)
    assert c.block_ids == [cached[1]]
    assert kv.num_evictions == 1
    assert kv.get_computed_blocks(make_request("d", range(9))) == [cached[0]]
