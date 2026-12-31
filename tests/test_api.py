"""The OpenAI-compatible server, driven over HTTP against a tiny model."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from conftest import make_core, make_tokenizer
from mini_vllm.engine.async_llm import AsyncLLM
from mini_vllm.entrypoints.openai.api_server import build_app

MODEL = "tiny-llama"


def make_client(api_key=None, **engine_args):
    core, reference = make_core("llama", **engine_args)
    engine = AsyncLLM(core.config, tokenizer=make_tokenizer(), engine_core=core)
    return TestClient(build_app(engine, api_key=api_key)), engine, reference


@pytest.fixture(scope="module")
def served():
    client, engine, reference = make_client()
    with client:
        yield client, engine, reference


@pytest.fixture
def client(served):
    return served[0]


def sse_events(response):
    events = [line[6:] for line in response.text.split("\n\n") if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    return [json.loads(e) for e in events[:-1]]


def greedy_text(served, prompt_ids, max_tokens):
    _, engine, reference = served
    with torch.no_grad():
        out = reference.generate(
            torch.tensor([prompt_ids]),
            attention_mask=torch.ones(1, len(prompt_ids), dtype=torch.long),
            max_new_tokens=max_tokens,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )[0, len(prompt_ids) :]
    return engine.tokenizer.decode(out, skip_special_tokens=True)


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok", "model": MODEL}
    models = client.get("/v1/models").json()
    assert models["data"][0]["id"] == MODEL
    assert models["data"][0]["max_model_len"] == 128


def test_completion(served, client):
    body = {
        "model": MODEL,
        "prompt": "Hello there",
        "max_tokens": 12,
        "temperature": 0,
        "ignore_eos": True,
    }
    r = client.post("/v1/completions", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["object"] == "text_completion" and data["model"] == MODEL
    choice = data["choices"][0]
    prompt_ids = served[1].tokenizer("Hello there").input_ids
    assert choice["text"] == greedy_text(served, prompt_ids, 12)
    assert choice["finish_reason"] == "length"
    assert data["usage"] == {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": 12,
        "total_tokens": len(prompt_ids) + 12,
        "prompt_tokens_details": None,
    }


def test_completion_stream_equals_non_stream(client):
    body = {"prompt": "streaming!", "max_tokens": 15, "temperature": 0, "ignore_eos": True}
    full = client.post("/v1/completions", json=body).json()["choices"][0]["text"]
    r = client.post(
        "/v1/completions", json={**body, "stream": True, "stream_options": {"include_usage": True}}
    )
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r)
    chunks, usage = events[:-1], events[-1]
    assert "".join(c["choices"][0]["text"] for c in chunks) == full
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert all(c["choices"][0].get("finish_reason") is None for c in chunks[:-1])
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 15
    assert len({e["id"] for e in events}) == 1


def test_completion_with_several_prompts(served, client):
    prompts = ["first prompt", "second", "and a third one"]
    body = {"prompt": prompts, "max_tokens": 8, "temperature": 0, "ignore_eos": True}
    data = client.post("/v1/completions", json=body).json()
    tokenizer = served[1].tokenizer
    for i, prompt in enumerate(prompts):
        choice = data["choices"][i]
        assert choice["index"] == i
        assert choice["text"] == greedy_text(served, tokenizer(prompt).input_ids, 8)
    assert data["usage"]["completion_tokens"] == 24

    events = sse_events(client.post("/v1/completions", json={**body, "stream": True}))
    for i in range(3):
        text = "".join(e["choices"][0]["text"] for e in events if e["choices"][0]["index"] == i)
        assert text == data["choices"][i]["text"]


def test_completion_accepts_token_ids(served, client):
    ids = served[1].tokenizer("tokens in").input_ids
    body = {"max_tokens": 5, "temperature": 0, "ignore_eos": True}
    by_ids = client.post("/v1/completions", json={**body, "prompt": ids}).json()
    by_text = client.post("/v1/completions", json={**body, "prompt": "tokens in"}).json()
    assert by_ids["choices"][0]["text"] == by_text["choices"][0]["text"]
    assert len(by_ids["choices"]) == 1


def test_stop_string(client):
    body = {"prompt": "stop test", "max_tokens": 30, "temperature": 0, "ignore_eos": True}
    full = client.post("/v1/completions", json=body).json()["choices"][0]["text"]
    stop = full[7:9]
    cut = full[: full.index(stop)]
    data = client.post("/v1/completions", json={**body, "stop": stop}).json()
    assert data["choices"][0]["text"] == cut
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["choices"][0]["stop_reason"] == stop
    assert data["usage"]["completion_tokens"] < 30

    events = sse_events(
        client.post("/v1/completions", json={**body, "stop": [stop], "stream": True})
    )
    assert "".join(e["choices"][0]["text"] for e in events) == cut
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


def test_seed_makes_sampling_reproducible(client):
    body = {"prompt": "sample", "max_tokens": 20, "temperature": 1.0, "ignore_eos": True}
    texts = [
        client.post("/v1/completions", json={**body, "seed": seed}).json()["choices"][0]["text"]
        for seed in (7, 7, 8)
    ]
    assert texts[0] == texts[1] != texts[2]


def test_completion_logprobs(client):
    body = {"prompt": "lp", "max_tokens": 4, "temperature": 0, "logprobs": 3, "ignore_eos": True}
    choice = client.post("/v1/completions", json=body).json()["choices"][0]
    lp = choice["logprobs"]
    assert "".join(lp["tokens"]) == choice["text"]
    assert len(lp["token_logprobs"]) == 4 and all(v <= 0 for v in lp["token_logprobs"])
    assert all(len(top) == 3 for top in lp["top_logprobs"])
    assert lp["text_offset"] == [0, 1, 2, 3]
    # Greedy: the chosen token is the most likely one.
    for token, value, top in zip(lp["tokens"], lp["token_logprobs"], lp["top_logprobs"]):
        assert top[token] == pytest.approx(value) == pytest.approx(max(top.values()))


def test_chat_completion(served, client):
    messages = [{"role": "user", "content": "hi"}]
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 10,
        "temperature": 0,
        "ignore_eos": True,
    }
    data = client.post("/v1/chat/completions", json=body).json()
    assert data["object"] == "chat.completion"
    message = data["choices"][0]["message"]
    tokenizer = served[1].tokenizer
    prompt_ids = tokenizer("<|user|>hi<|assistant|>", add_special_tokens=False).input_ids
    assert len(prompt_ids) == 4  # the role markers are single special tokens
    assert message == {"role": "assistant", "content": greedy_text(served, prompt_ids, 10)}
    assert data["usage"]["prompt_tokens"] == 4

    # Content parts are accepted too.
    parts = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    again = client.post("/v1/chat/completions", json={**body, "messages": parts}).json()
    assert again["choices"][0]["message"] == message


def test_chat_completion_stream(client):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 10,
        "temperature": 0,
        "ignore_eos": True,
    }
    full = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]["content"]
    events = sse_events(client.post("/v1/chat/completions", json={**body, "stream": True}))
    assert all(e["object"] == "chat.completion.chunk" for e in events)
    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(e["choices"][0]["delta"].get("content") or "" for e in events) == full
    assert events[-1]["choices"][0]["finish_reason"] == "length"


def test_chat_logprobs(client):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 2,
        "ignore_eos": True,
    }
    content = client.post("/v1/chat/completions", json=body).json()["choices"][0]["logprobs"][
        "content"
    ]
    assert len(content) == 3
    assert all(
        len(c["top_logprobs"]) == 2 and c["bytes"] == list(c["token"].encode()) for c in content
    )


def test_chat_without_max_tokens_fills_the_context(client):
    body = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "ignore_eos": True}
    data = client.post("/v1/chat/completions", json=body).json()
    assert data["usage"]["total_tokens"] == 128
    assert data["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize(
    "path,body,status,fragment",
    [
        ("/v1/completions", {"model": "nope", "prompt": "x"}, 404, "does not exist"),
        ("/v1/completions", {"prompt": "x" * 200}, 400, "context length"),
        ("/v1/completions", {"prompt": "x", "max_tokens": 500}, 400, "context length"),
        ("/v1/completions", {"prompt": "x", "n": 2}, 400, "n=1"),
        ("/v1/completions", {"prompt": "x", "temperature": -1}, 400, "temperature"),
        ("/v1/completions", {"prompt": [5, 99999]}, 400, "vocabulary"),
        ("/v1/completions", {"prompt": ["ok", "x" * 200]}, 400, "context length"),
        ("/v1/completions", {}, 400, "prompt"),
        ("/v1/chat/completions", {"messages": []}, 400, "messages"),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "x"}], "top_logprobs": 2},
            400,
            "logprobs",
        ),
    ],
)
def test_errors_use_the_openai_format(client, path, body, status, fragment):
    r = client.post(path, json=body)
    assert r.status_code == status, r.text
    error = r.json()["error"]
    assert fragment in error["message"]
    assert error["code"] == status
    # A rejected request leaves nothing behind in the engine.
    assert client.get("/stats").json()["num_requests_running"] == 0


def test_chat_requires_a_chat_template():
    client, engine, _ = make_client()
    engine.tokenizer.chat_template = None
    with client:
        r = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}
        )
        assert r.status_code == 400 and "chat template" in r.json()["error"]["message"]
        assert client.get("/stats").json()["chat"] is False


def test_tokenize_roundtrip(client):
    tokens = client.post("/tokenize", json={"prompt": "round trip"}).json()
    assert tokens["count"] == len(tokens["tokens"]) == 10
    text = client.post("/detokenize", json={"tokens": tokens["tokens"]}).json()
    assert text == {"prompt": "round trip"}


def test_prefix_cache_is_reported_in_usage():
    client, _, _ = make_client()
    with client:
        body = {"prompt": "a long shared prefix " * 3, "max_tokens": 4, "temperature": 0}
        first = client.post("/v1/completions", json=body).json()
        second = client.post("/v1/completions", json=body).json()
        assert first["usage"]["prompt_tokens_details"] is None
        cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert cached == 60  # 63 prompt tokens, block size 4, one token recomputed
        assert second["choices"][0]["text"] == first["choices"][0]["text"]
        stats = client.get("/stats").json()
        assert stats["prefix_cache_hit_rate_pct"] == pytest.approx(100 * 60 / 126, abs=0.1)


def test_metrics_and_stats():
    client, _, _ = make_client()
    with client:
        for _ in range(2):
            client.post(
                "/v1/completions", json={"prompt": "count me", "max_tokens": 5, "ignore_eos": True}
            )
        stats = client.get("/stats").json()
        assert stats["model"] == MODEL and stats["chat"] is True
        assert stats["generation_tokens_total"] == 10
        assert stats["prompt_tokens_total"] == 16
        assert stats["requests_finished"] == {"length": 2}
        assert stats["num_requests_running"] == stats["num_requests_waiting"] == 0
        assert stats["kv_cache_usage_pct"] == 0.0

        text = client.get("/metrics").text
        label = f'{{model_name="{MODEL}"}}'
        assert f"mini_vllm:generation_tokens_total{label} 10" in text
        assert f"mini_vllm:num_requests_running{label} 0" in text
        assert (
            f'mini_vllm:request_success_total{{model_name="{MODEL}",finished_reason="length"}} 2'
            in text
        )
        assert f"mini_vllm:e2e_request_latency_seconds_count{label} 2" in text


def test_api_key():
    client, _, _ = make_client(api_key="secret")
    with client:
        body = {"prompt": "x", "max_tokens": 1}
        assert client.get("/health").status_code == 200  # probes stay open
        r = client.post("/v1/completions", json=body)
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
        wrong = client.post("/v1/completions", json=body, headers={"Authorization": "Bearer nope"})
        assert wrong.status_code == 401
        ok = client.post("/v1/completions", json=body, headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200


def test_root_shows_a_landing_page(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert MODEL in r.text and "/docs" in r.text
    assert client.get("/favicon.ico").status_code == 204
    assert client.get("/docs").status_code == 200


def test_root_serves_the_built_dashboard(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>dashboard</html>")
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    core, _ = make_core("llama")
    engine = AsyncLLM(core.config, tokenizer=make_tokenizer(), engine_core=core)
    with TestClient(build_app(engine, dashboard_dir=tmp_path)) as client:
        assert client.get("/").text == "<html>dashboard</html>"
        assert client.get("/assets/app.js").text == "console.log(1)"
        assert client.get("/health").status_code == 200
