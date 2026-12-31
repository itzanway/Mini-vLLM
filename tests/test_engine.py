"""End-to-end behaviour of the engine core: whatever the scheduler does
(batching, chunking, preempting, caching), every request must get exactly the
tokens the reference model would generate for it on its own."""

import pytest
import torch

from conftest import EOS_ID, VOCAB_SIZE, make_core
from mini_vllm.request import EngineCoreRequest
from mini_vllm.sampling_params import SamplingParams

GREEDY = dict(temperature=0.0)


def make_prompts(lengths, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(1, VOCAB_SIZE, (n,), generator=gen).tolist() for n in lengths]


def reference_generate(reference, prompt, max_tokens):
    with torch.no_grad():
        out = reference.generate(
            torch.tensor([prompt]),
            attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
            max_new_tokens=max_tokens,
            do_sample=False,
            eos_token_id=EOS_ID,
            pad_token_id=EOS_ID,
        )
    return out[0, len(prompt) :].tolist()


def run(core, requests, arrivals=None, max_steps=2000):
    """Drive the core until every request finished. ``arrivals[i]`` is the
    step at which request i is submitted. Returns ({id: tokens}, {id: last output})."""
    arrivals = arrivals or [0] * len(requests)
    pending = sorted(zip(arrivals, range(len(requests))))
    tokens = {r.request_id: [] for r in requests}
    last = {}
    for step in range(max_steps):
        while pending and pending[0][0] <= step:
            core.add_request(requests[pending.pop(0)[1]])
        for output in core.step():
            tokens[output.request_id].extend(output.new_token_ids)
            last[output.request_id] = output
        if not pending and not core.has_unfinished_requests():
            return tokens, last
    raise AssertionError("engine did not finish")


def make_requests(prompts, max_tokens=12, **params):
    params = {**GREEDY, **params}
    return [
        EngineCoreRequest(f"r{i}", p, SamplingParams(max_tokens=max_tokens, **params))
        for i, p in enumerate(prompts)
    ]


def assert_all_blocks_free(core):
    kv = core.scheduler.kv_cache_manager
    assert kv.num_free_blocks == kv.num_blocks
    assert all(c == 0 for c in kv._ref_cnt)
    assert not core.scheduler.running and not core.scheduler.waiting


def test_continuous_batching_matches_reference(arch):
    """Requests of different lengths arriving at different times."""
    core, reference = make_core(arch, max_num_seqs=3)
    prompts = make_prompts([5, 23, 1, 40, 9, 17])
    requests = make_requests(prompts)
    tokens, last = run(core, requests, arrivals=[0, 0, 1, 3, 3, 10])
    for request, prompt in zip(requests, prompts):
        assert tokens[request.request_id] == reference_generate(reference, prompt, 12)
        assert last[request.request_id].finish_reason in ("stop", "length")
    assert_all_blocks_free(core)


def test_requests_join_a_running_batch():
    core, _ = make_core("gpt2", max_num_seqs=4)
    first, second = make_requests(make_prompts([6, 6]), max_tokens=20, ignore_eos=True)
    core.add_request(first)
    for _ in range(3):
        core.step()
    core.add_request(second)
    outputs = core.step()  # second is prefilled in the same step first decodes
    assert {o.request_id for o in outputs} == {"r0", "r1"}
    assert core.get_stats().last_batch_size == 2


def test_max_num_seqs_is_respected():
    core, _ = make_core("gpt2", max_num_seqs=2)
    for request in make_requests(make_prompts([4] * 5), max_tokens=6, ignore_eos=True):
        core.add_request(request)
    while core.has_unfinished_requests():
        core.step()
        assert len(core.scheduler.running) <= 2


def test_chunked_prefill_matches_reference(arch):
    """A token budget smaller than the prompts forces multi-step prefill."""
    core, reference = make_core(arch, max_num_batched_tokens=7)
    prompts = make_prompts([30, 3, 19])
    requests = make_requests(prompts)
    tokens, _ = run(core, requests)
    for request, prompt in zip(requests, prompts):
        assert tokens[request.request_id] == reference_generate(reference, prompt, 12)
    assert_all_blocks_free(core)


def test_preemption_matches_reference(arch):
    """With a KV cache too small for all sequences the scheduler must
    preempt and later recompute -- without changing anyone's output."""
    # max_model_len 64 / block 4 = 16 blocks minimum; 20 blocks = 80 slots,
    # not enough for three sequences growing to ~40 tokens each.
    core, reference = make_core(
        arch, max_model_len=64, num_kv_blocks=20, enable_prefix_caching=False
    )
    prompts = make_prompts([20, 22, 18])
    requests = make_requests(prompts, max_tokens=20, ignore_eos=True)
    tokens, _ = run(core, requests)
    assert core.scheduler.num_preemptions > 0
    for request, prompt in zip(requests, prompts):
        with torch.no_grad():
            expected = reference.generate(
                torch.tensor([prompt]),
                attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
                max_new_tokens=20,
                do_sample=False,
                eos_token_id=None,
                pad_token_id=EOS_ID,
            )[0, len(prompt) :].tolist()
        assert tokens[request.request_id] == expected
    assert_all_blocks_free(core)


def test_prefix_cache_reuses_blocks_and_keeps_outputs(arch):
    core, reference = make_core(arch)
    shared = make_prompts([26])[0]
    prompts = [shared + [5, 6, 7], shared + [8, 9], shared + [5, 6, 7]]
    expected = [reference_generate(reference, p, 10) for p in prompts]

    # One after the other: later requests hit blocks the earlier ones left.
    cached = []
    for i, prompt in enumerate(prompts):
        request = make_requests([prompt], max_tokens=10)[0]
        request.request_id = f"seq{i}"
        tokens, last = run(core, [request])
        assert tokens[request.request_id] == expected[i]
        cached.append(last[request.request_id].num_cached_tokens)
    # block_size is 4: 26 shared tokens = 6 full shared blocks = 24 tokens.
    assert cached == [0, 24, 28]
    assert_all_blocks_free(core)

    stats = core.get_stats().scheduler
    assert stats.prefix_cache_hits == 52
    assert stats.num_cached_blocks > 0


def test_prefix_cache_shared_between_running_requests():
    core, reference = make_core("llama")
    shared = make_prompts([33])[0]
    prompts = [shared + [11], shared + [12, 13]]
    requests = make_requests(prompts, max_tokens=10)
    # The second arrives while the first is still decoding and shares its blocks.
    tokens, last = run(core, requests, arrivals=[0, 2])
    assert last["r1"].num_cached_tokens == 32
    for request, prompt in zip(requests, prompts):
        assert tokens[request.request_id] == reference_generate(reference, prompt, 10)
    assert_all_blocks_free(core)


def test_prefix_cache_can_be_disabled():
    core, _ = make_core("gpt2", enable_prefix_caching=False)
    prompt = make_prompts([30])[0]
    for i in range(2):
        request = make_requests([prompt])[0]
        request.request_id = f"seq{i}"
        _, last = run(core, [request])
        assert last[request.request_id].num_cached_tokens == 0


def test_cached_blocks_are_evicted_when_memory_is_needed():
    core, reference = make_core("gpt2", max_model_len=64, num_kv_blocks=16)
    kv = core.scheduler.kv_cache_manager
    for i, prompt in enumerate(make_prompts([40, 41, 42, 43], seed=5)):
        request = make_requests([prompt], max_tokens=8)[0]
        request.request_id = f"seq{i}"
        tokens, _ = run(core, [request])
        assert tokens[request.request_id] == reference_generate(reference, prompt, 8)
    assert kv.num_evictions > 0
    assert_all_blocks_free(core)


def test_abort_frees_kv_cache():
    core, _ = make_core("gpt2", max_num_seqs=1)
    running, waiting = make_requests(make_prompts([10, 10]), max_tokens=50, ignore_eos=True)
    core.add_request(running)
    core.add_request(waiting)
    for _ in range(3):
        core.step()
    assert core.scheduler.kv_cache_manager.usage > 0
    core.abort_requests(["r0", "r1", "does-not-exist"])
    assert not core.has_unfinished_requests()
    assert core.step() == []
    assert_all_blocks_free(core)


def test_finish_reasons():
    core, reference = make_core("gpt2")
    prompt = make_prompts([8])[0]
    greedy = reference_generate(reference, prompt, 6)

    length = EngineCoreRequest(
        "length", prompt, SamplingParams(max_tokens=3, **GREEDY, ignore_eos=True)
    )
    stop_tok = EngineCoreRequest(
        "stop",
        prompt,
        SamplingParams(max_tokens=6, **GREEDY, ignore_eos=True, stop_token_ids=[greedy[1]]),
    )
    tokens, last = run(core, [length, stop_tok])
    assert tokens["length"] == greedy[:3]
    assert last["length"].finish_reason == "length"
    assert tokens["stop"] == greedy[: greedy.index(greedy[1]) + 1]
    assert last["stop"].finish_reason == "stop"
    assert last["stop"].stop_reason == greedy[1]


def test_eos_stops_generation_unless_ignored():
    core, _ = make_core("gpt2")
    prompt = make_prompts([8])[0]
    # Architecture independent way to hit EOS: every token id counts as one.
    core.scheduler.eos_token_ids = frozenset(range(VOCAB_SIZE))
    stopped = EngineCoreRequest("a", prompt, SamplingParams(max_tokens=5, **GREEDY))
    ignored = EngineCoreRequest(
        "b", prompt, SamplingParams(max_tokens=5, **GREEDY, ignore_eos=True)
    )
    tokens, last = run(core, [stopped, ignored])
    assert len(tokens["a"]) == 1 and last["a"].finish_reason == "stop"
    assert len(tokens["b"]) == 5 and last["b"].finish_reason == "length"


def test_generation_stops_at_context_limit():
    core, _ = make_core("gpt2", max_model_len=32)
    prompt = make_prompts([28])[0]
    request = EngineCoreRequest(
        "a", prompt, SamplingParams(max_tokens=100, **GREEDY, ignore_eos=True)
    )
    tokens, last = run(core, [request])
    assert len(tokens["a"]) == 4
    assert last["a"].finish_reason == "length"


def test_seeded_sampling_is_reproducible():
    prompt = make_prompts([12])[0]

    def sample(seed, with_company):
        core, _ = make_core("gpt2")
        requests = [
            EngineCoreRequest(
                "x",
                prompt,
                SamplingParams(
                    max_tokens=15, temperature=1.0, top_p=0.95, seed=seed, ignore_eos=True
                ),
            )
        ]
        if with_company:
            requests += make_requests(make_prompts([7, 19], seed=9), max_tokens=15, ignore_eos=True)
        return run(core, requests)[0]["x"]

    assert sample(1, False) == sample(1, False)
    # A request's tokens do not depend on what it is batched with.
    assert sample(1, False) == sample(1, True)
    assert sample(1, False) != sample(2, False)


def test_invalid_requests_are_rejected():
    core, _ = make_core("gpt2", max_model_len=32)
    with pytest.raises(ValueError, match="at least one token"):
        core.add_request(EngineCoreRequest("a", [], SamplingParams()))
    with pytest.raises(ValueError, match="context length"):
        core.add_request(EngineCoreRequest("b", [1] * 32, SamplingParams()))
    core.add_request(EngineCoreRequest("c", [1, 2], SamplingParams()))
    with pytest.raises(ValueError, match="duplicate"):
        core.add_request(EngineCoreRequest("c", [1, 2], SamplingParams()))


def test_kv_cache_must_fit_one_full_sequence():
    with pytest.raises(ValueError, match="KV cache"):
        make_core("gpt2", max_model_len=64, num_kv_blocks=8)
