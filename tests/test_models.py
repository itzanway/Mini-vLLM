"""Our model re-implementations + paged KV cache must reproduce the Hugging
Face reference models."""

import torch

from conftest import VOCAB_SIZE, make_core
from mini_vllm.core.scheduler import ScheduledRequest
from mini_vllm.request import EngineCoreRequest, Request
from mini_vllm.sampling_params import SamplingParams


def _request(core, rid, token_ids):
    request = Request(EngineCoreRequest(rid, list(token_ids), SamplingParams()), frozenset())
    return request


def _run(core, request, num_new_tokens):
    """Run ``num_new_tokens`` more tokens of ``request`` through the model and
    return the logits of each of them."""
    kv = core.scheduler.kv_cache_manager
    assert kv.allocate_slots(request, request.num_computed_tokens + num_new_tokens)
    runner = core.model_runner
    with torch.inference_mode():
        hidden = runner._forward([ScheduledRequest(request, num_new_tokens)])
        logits = runner.model.compute_logits(hidden[0])
    request.num_computed_tokens += num_new_tokens
    return logits


def test_prefill_logits_match_reference(arch):
    core, reference = make_core(arch)
    tokens = torch.randint(1, VOCAB_SIZE, (37,), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = reference(tokens[None]).logits[0]
    logits = _run(core, _request(core, "a", tokens.tolist()), len(tokens))
    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)


def test_chunked_prefill_and_decode_match_reference(arch):
    """Feeding the sequence in pieces (odd chunk sizes that straddle blocks,
    then token by token) must give the same logits as one full pass: this is
    what proves the KV cache is read back correctly."""
    core, reference = make_core(arch)
    tokens = torch.randint(1, VOCAB_SIZE, (41,), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected = reference(tokens[None]).logits[0]
    request = _request(core, "a", tokens.tolist())
    pieces = [_run(core, request, n) for n in (5, 1, 9, 2)]
    pieces += [_run(core, request, 1) for _ in range(41 - 17)]
    torch.testing.assert_close(torch.cat(pieces), expected, atol=1e-4, rtol=1e-4)


def test_mixed_batch_matches_reference(arch):
    """Sequences of different lengths and progress in one forward pass."""
    core, reference = make_core(arch)
    gen = torch.Generator().manual_seed(3)
    seqs = [torch.randint(1, VOCAB_SIZE, (n,), generator=gen) for n in (3, 30, 11)]
    requests = [_request(core, str(i), s.tolist()) for i, s in enumerate(seqs)]
    # Request 1 already has 13 tokens cached before the batched pass.
    _run(core, requests[1], 13)

    kv = core.scheduler.kv_cache_manager
    group = []
    for request in requests:
        n = request.num_tokens - request.num_computed_tokens
        assert kv.allocate_slots(request, request.num_tokens)
        group.append(ScheduledRequest(request, n))
    with torch.inference_mode():
        hidden = core.model_runner._forward(group)
        for row, (item, seq) in enumerate(zip(group, seqs)):
            got = core.model_runner.model.compute_logits(hidden[row, : item.num_new_tokens])
            with torch.no_grad():
                expected = reference(seq[None]).logits[0, -item.num_new_tokens :]
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)
