import pytest
import torch

from mini_vllm.request import EngineCoreRequest, Request
from mini_vllm.sampling.sampler import Sampler
from mini_vllm.sampling_params import SamplingParams

VOCAB = 50


def req(prompt=(1, 2, 3), output=(), **params):
    request = Request(EngineCoreRequest("r", list(prompt), SamplingParams(**params)), frozenset())
    for token in output:
        request.append_output_token(token)
    return request


def logits(n=1, seed=0):
    return torch.randn(n, VOCAB, generator=torch.Generator().manual_seed(seed))


def draw(request, row, n=300):
    sampler = Sampler(seed=0)
    return {sampler(row.clone(), [request])[0].token_id for _ in range(n)}


def test_greedy_is_argmax():
    x = logits(4)
    out = Sampler()(x.clone(), [req(temperature=0.0) for _ in range(4)])
    assert [o.token_id for o in out] == x.argmax(-1).tolist()


def test_each_row_uses_its_own_params():
    x = logits(3)
    requests = [
        req(temperature=0.0),
        req(temperature=1.0, top_k=1),
        req(temperature=5.0, top_p=1e-6),
    ]
    out = Sampler()(x.clone(), requests)
    assert [o.token_id for o in out] == x.argmax(-1).tolist()


def test_top_k_limits_the_support():
    x = logits()
    allowed = set(x[0].topk(5).indices.tolist())
    seen = draw(req(temperature=3.0, top_k=5), x)
    assert seen <= allowed and len(seen) > 1


def test_top_p_keeps_smallest_set_reaching_the_mass():
    x = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    assert draw(req(top_p=0.5), x) == {0}
    assert draw(req(top_p=0.7), x) == {0, 1}
    assert draw(req(top_p=0.81), x) == {0, 1, 2}
    assert draw(req(top_p=1.0), x, n=600) == {0, 1, 2, 3}


def test_temperature_sharpens_the_distribution():
    x = logits()
    assert len(draw(req(temperature=0.05), x)) < len(draw(req(temperature=3.0), x))


def test_request_seed_is_reproducible():
    x = logits(1, seed=3)

    def tokens(seed):
        request = req(temperature=1.5, seed=seed)
        sampler = Sampler()
        return [sampler(x.clone(), [request])[0].token_id for _ in range(20)]

    assert tokens(42) == tokens(42)
    assert tokens(42) != tokens(43)


def test_repetition_penalty_discourages_seen_tokens():
    x = torch.zeros(1, VOCAB)
    x[0, 7], x[0, 9] = 5.0, 4.0
    assert Sampler()(x.clone(), [req(temperature=0.0)])[0].token_id == 7
    penalised = req(prompt=(7,), temperature=0.0, repetition_penalty=2.0)
    assert Sampler()(x.clone(), [penalised])[0].token_id == 9


def test_presence_and_frequency_penalties_apply_to_generated_tokens():
    x = torch.zeros(1, VOCAB)
    x[0, 7], x[0, 9] = 5.0, 4.0
    # Token 7 is in the prompt only: OpenAI-style penalties ignore the prompt.
    assert (
        Sampler()(x.clone(), [req(prompt=(7,), temperature=0.0, presence_penalty=2.0)])[0].token_id
        == 7
    )
    assert (
        Sampler()(x.clone(), [req(output=(7,), temperature=0.0, presence_penalty=2.0)])[0].token_id
        == 9
    )
    once = req(output=(7,), temperature=0.0, frequency_penalty=0.6)
    thrice = req(output=(7, 7, 7), temperature=0.0, frequency_penalty=0.6)
    assert Sampler()(x.clone(), [once])[0].token_id == 7
    assert Sampler()(x.clone(), [thrice])[0].token_id == 9


def test_logprobs():
    x = logits(2)
    out = Sampler()(x.clone(), [req(temperature=0.0, logprobs=3), req(temperature=0.0)])
    lp = out[0].logprobs
    expected = torch.log_softmax(x[0], -1)
    assert lp.token_id == out[0].token_id
    assert lp.logprob == pytest.approx(expected.max().item(), abs=1e-5)
    assert [t for t, _ in lp.top] == expected.topk(3).indices.tolist()
    assert lp.top[0][1] == pytest.approx(lp.logprob)
    assert out[1].logprobs is None


@pytest.mark.parametrize(
    "bad",
    [
        dict(temperature=-1),
        dict(top_p=0),
        dict(top_p=1.5),
        dict(top_k=-1),
        dict(max_tokens=0),
        dict(repetition_penalty=0),
        dict(logprobs=50),
        dict(stop=[""]),
        dict(presence_penalty=3),
    ],
)
def test_sampling_params_validation(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)
