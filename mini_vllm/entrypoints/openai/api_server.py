"""OpenAI-compatible HTTP server.

GET  /health                  liveness (503 once the engine has died)
GET  /v1/models
POST /v1/completions          text completion, optionally streamed (SSE)
POST /v1/chat/completions     chat completion, optionally streamed (SSE)
POST /tokenize, /detokenize
GET  /metrics                 Prometheus text format
GET  /stats                   the same numbers as JSON, for the dashboard
"""

from __future__ import annotations

import asyncio
import hmac
import html
import time
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from mini_vllm.engine.async_llm import AsyncLLM, EngineDeadError
from mini_vllm.entrypoints.openai import protocol as p
from mini_vllm.outputs import LogprobEntry, RequestOutput
from mini_vllm.version import __version__

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",  # tell nginx not to buffer the stream
}


class APIError(Exception):
    def __init__(self, status_code: int, message: str, error_type: str) -> None:
        self.status_code = status_code
        self.message = message
        self.error_type = error_type


def _error_response(status_code: int, message: str, error_type: str) -> JSONResponse:
    body = p.ErrorResponse(error=p.ErrorInfo(message=message, type=error_type, code=status_code))
    return JSONResponse(body.model_dump(), status_code=status_code)


def _sse(model) -> str:
    return f"data: {model.model_dump_json(exclude_none=True)}\n\n"


def _usage(outputs: list[RequestOutput]) -> p.UsageInfo:
    prompt = sum(o.num_prompt_tokens for o in outputs)
    completion = sum(len(o.token_ids) for o in outputs)
    cached = sum(o.num_cached_tokens for o in outputs)
    return p.UsageInfo(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details={"cached_tokens": cached} if cached else None,
    )


def _completion_logprobs(
    entries: Optional[list[LogprobEntry]], text_offset: int = 0
) -> Optional[p.CompletionLogprobs]:
    if entries is None:
        return None
    out = p.CompletionLogprobs()
    for entry in entries:
        out.tokens.append(entry.token)
        out.token_logprobs.append(entry.logprob)
        out.top_logprobs.append(dict(entry.top))
        out.text_offset.append(text_offset)
        text_offset += len(entry.token)
    return out


def _chat_logprobs(entries: Optional[list[LogprobEntry]]) -> Optional[p.ChatLogprobs]:
    if entries is None:
        return None
    return p.ChatLogprobs(
        content=[
            p.ChatTokenLogprob(
                token=e.token,
                logprob=e.logprob,
                bytes=list(e.token.encode()),
                top_logprobs=[
                    p.ChatTopLogprob(token=t, logprob=lp, bytes=list(t.encode())) for t, lp in e.top
                ],
            )
            for e in entries
        ]
    )


async def _merge(generators: list[AsyncGenerator]) -> AsyncIterator[tuple[int, object]]:
    """Interleave several async generators, yielding (index, item). Closing
    the merged iterator closes all of them."""
    if len(generators) == 1:
        async with aclosing(generators[0]) as gen:
            async for item in gen:
                yield 0, item
        return

    queue: asyncio.Queue = asyncio.Queue()
    done = object()

    async def pump(index: int, gen: AsyncGenerator) -> None:
        try:
            async with aclosing(gen):
                async for item in gen:
                    queue.put_nowait((index, item))
            queue.put_nowait((index, done))
        except Exception as exc:  # delivered to the consumer
            queue.put_nowait((index, exc))

    tasks = [asyncio.create_task(pump(i, g)) for i, g in enumerate(generators)]
    try:
        remaining = len(tasks)
        while remaining:
            index, item = await queue.get()
            if item is done:
                remaining -= 1
            elif isinstance(item, Exception):
                raise item
            else:
                yield index, item
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _cancel_on_disconnect(raw_request: Request, coro):
    """Await ``coro``, but cancel it (aborting its engine requests) if the
    client disconnects first. Used for non-streaming requests; streaming ones
    are cancelled by the server when the connection drops."""
    task = asyncio.ensure_future(coro)

    async def wait_for_disconnect() -> None:
        while True:
            message = await raw_request.receive()
            if message["type"] == "http.disconnect":
                return

    watcher = asyncio.ensure_future(wait_for_disconnect())
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        return Response(status_code=499)  # client closed request
    finally:
        for pending in (task, watcher):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


_LANDING_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>mini-vLLM</title>
<style>body{{font:15px/1.6 system-ui,sans-serif;max-width:640px;margin:48px auto;padding:0 20px;
background:#09090f;color:#e2e8f0}}a{{color:#60a5fa}}code{{background:#14141f;padding:2px 6px;
border-radius:4px}}li{{margin:4px 0}}</style></head><body>
<h1>mini-vLLM</h1>
<p>Serving <code>{model}</code>. This is the API server; it speaks the OpenAI API under
<code>/v1</code>.</p>
<ul>
<li><a href="/docs">/docs</a> &mdash; interactive API reference</li>
<li><a href="/v1/models">/v1/models</a>, <code>POST /v1/completions</code>,
<code>POST /v1/chat/completions</code></li>
<li><a href="/stats">/stats</a> (JSON), <a href="/metrics">/metrics</a> (Prometheus),
<a href="/health">/health</a></li>
</ul>
<p>The dashboard is not built. Run <code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>
and restart the server to get it on this page, or use <code>npm run dev</code> for
<a href="http://localhost:3000">localhost:3000</a>.</p>
</body></html>"""


def find_dashboard_dir() -> Optional[Path]:
    """The built dashboard (``frontend/dist``) of a source checkout, if any."""
    dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    return dist if (dist / "index.html").is_file() else None


def build_app(
    engine: AsyncLLM,
    api_key: Optional[str] = None,
    dashboard_dir: Optional[Path] = None,
) -> FastAPI:
    """``dashboard_dir``: a built dashboard to serve at ``/``. Without it the
    root shows a small landing page."""
    model_name = engine.config.model_name
    tokenizer = engine.tokenizer
    started_at = time.time()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        engine.shutdown()

    app = FastAPI(
        title="mini-vLLM",
        description="OpenAI-compatible server of the mini-vLLM inference engine",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    if api_key:

        @app.middleware("http")
        async def check_api_key(request: Request, call_next):
            if request.method != "OPTIONS" and request.url.path.startswith("/v1"):
                sent = request.headers.get("authorization", "")
                if not hmac.compare_digest(sent.encode(), f"Bearer {api_key}".encode()):
                    return _error_response(401, "Invalid API key.", "authentication_error")
            return await call_next(request)

    # ------------------------------------------------------------- errors

    @app.exception_handler(APIError)
    async def on_api_error(_: Request, exc: APIError):
        return _error_response(exc.status_code, exc.message, exc.error_type)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(_: Request, exc: RequestValidationError):
        details = "; ".join(
            f"{'.'.join(str(x) for x in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()
        )
        return _error_response(400, details, "invalid_request_error")

    @app.exception_handler(ValueError)
    async def on_value_error(_: Request, exc: ValueError):
        return _error_response(400, str(exc), "invalid_request_error")

    @app.exception_handler(EngineDeadError)
    async def on_engine_dead(_: Request, exc: EngineDeadError):
        return _error_response(500, "The inference engine has crashed.", "internal_error")

    def check_model(requested: Optional[str]) -> None:
        if requested is not None and requested != model_name:
            raise APIError(
                404,
                f"The model `{requested}` does not exist. This server serves `{model_name}`.",
                "not_found_error",
            )

    # ------------------------------------------------------------ plumbing

    if dashboard_dir is not None and (dashboard_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dashboard_dir / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    async def root():
        if dashboard_dir is not None:
            return FileResponse(dashboard_dir / "index.html")
        return HTMLResponse(_LANDING_PAGE.format(model=html.escape(model_name)))

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        return Response(status_code=204)

    @app.get("/health")
    async def health():
        if not engine.is_running:
            return _error_response(503, "The inference engine has crashed.", "internal_error")
        return {"status": "ok", "model": model_name}

    @app.get("/v1/models")
    async def list_models() -> p.ModelList:
        return p.ModelList(data=[p.ModelCard(id=model_name, max_model_len=engine.max_model_len)])

    @app.post("/tokenize")
    async def tokenize(request: p.TokenizeRequest) -> p.TokenizeResponse:
        check_model(request.model)
        tokens = engine.processor.tokenize(request.prompt, request.add_special_tokens)
        return p.TokenizeResponse(
            count=len(tokens), max_model_len=engine.max_model_len, tokens=tokens
        )

    @app.post("/detokenize")
    async def detokenize(request: p.DetokenizeRequest) -> p.DetokenizeResponse:
        check_model(request.model)
        engine.processor.tokenize(request.tokens)  # validates the ids
        return p.DetokenizeResponse(prompt=tokenizer.decode(request.tokens))

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(engine.metrics.render_prometheus(model_name, engine.get_stats()))

    @app.get("/stats")
    async def stats():
        s = engine.get_stats()
        sched = s.scheduler
        m = engine.metrics
        runner = engine.engine_core.model_runner
        return {
            "model": model_name,
            "device": str(runner.device),
            "dtype": str(runner.dtype).removeprefix("torch."),
            "chat": tokenizer.chat_template is not None,
            "max_model_len": engine.max_model_len,
            "max_num_seqs": engine.config.max_num_seqs,
            "uptime_seconds": round(time.time() - started_at, 1),
            "num_requests_running": sched.num_running,
            "num_requests_waiting": sched.num_waiting,
            "last_batch_size": s.last_batch_size if sched.num_running else 0,
            "generation_tokens_per_second": round(s.generation_tokens_per_second, 1),
            "generation_tokens_total": s.generation_tokens_total,
            "prompt_tokens_total": m.prompt_tokens,
            "requests_finished": dict(m.finished),
            "mean_time_to_first_token_s": round(m.time_to_first_token.mean, 4),
            "kv_cache_usage_pct": round(100 * sched.kv_cache_usage, 1),
            "kv_cache_blocks": sched.num_kv_blocks,
            "kv_cache_block_size": engine.config.block_size,
            "kv_cache_bytes": runner.kv_cache.nbytes,
            "prefix_cache_enabled": engine.config.enable_prefix_caching,
            "prefix_cache_blocks": sched.num_cached_blocks,
            "prefix_cache_hit_rate_pct": round(
                100 * sched.prefix_cache_hits / max(sched.prefix_cache_queries, 1), 1
            ),
            "num_preemptions": sched.num_preemptions,
        }

    # -------------------------------------------------------- completions

    @app.post("/v1/completions")
    async def create_completion(request: p.CompletionRequest, raw_request: Request):
        check_model(request.model)
        params = request.to_sampling_params()
        prompt = request.prompt
        # A string or one list of token ids is a single prompt.
        if isinstance(prompt, str) or (prompt and isinstance(prompt[0], int)):
            prompts = [prompt]
        else:
            prompts = list(prompt)
        if not prompts:
            raise ValueError("prompt must not be empty")

        response_id = p._id("cmpl")
        # Validate every prompt before starting any of them.
        for item in prompts:
            engine.processor.process("validate", item, params)
        generators = [
            engine.generate(item, params, request_id=f"{response_id}-{i}")
            for i, item in enumerate(prompts)
        ]

        if request.stream:
            return StreamingResponse(
                completion_stream(request, response_id, generators),
                media_type="text/event-stream",
                headers=_SSE_HEADERS,
            )

        async def collect() -> p.CompletionResponse:
            final: dict[int, RequestOutput] = {}
            async with aclosing(_merge(generators)) as merged:
                async for index, output in merged:
                    if output.finished:
                        final[index] = output
            outputs = [final[i] for i in range(len(prompts))]
            return p.CompletionResponse(
                id=response_id,
                model=model_name,
                choices=[
                    p.CompletionChoice(
                        index=i,
                        text=o.text,
                        logprobs=_completion_logprobs(o.logprobs),
                        finish_reason=o.finish_reason,
                        stop_reason=o.stop_reason,
                    )
                    for i, o in enumerate(outputs)
                ],
                usage=_usage(outputs),
            )

        return await _cancel_on_disconnect(raw_request, collect())

    async def completion_stream(
        request: p.CompletionRequest, response_id: str, generators: list
    ) -> AsyncGenerator[str, None]:
        final: list[RequestOutput] = []
        offsets = [0] * len(generators)
        try:
            async with aclosing(_merge(generators)) as merged:
                async for index, output in merged:
                    if output.finished:
                        final.append(output)
                    if not (output.delta_text or output.finished or output.delta_logprobs):
                        continue
                    logprobs = _completion_logprobs(output.delta_logprobs, offsets[index])
                    offsets[index] += sum(len(e.token) for e in output.delta_logprobs or [])
                    yield _sse(
                        p.CompletionResponse(
                            id=response_id,
                            model=model_name,
                            choices=[
                                p.CompletionChoice(
                                    index=index,
                                    text=output.delta_text,
                                    logprobs=logprobs,
                                    finish_reason=output.finish_reason,
                                    stop_reason=output.stop_reason,
                                )
                            ],
                        )
                    )
            if request.include_usage:
                yield _sse(
                    p.CompletionResponse(
                        id=response_id, model=model_name, choices=[], usage=_usage(final)
                    )
                )
        except EngineDeadError:
            yield _sse(
                p.ErrorResponse(
                    error=p.ErrorInfo(
                        message="The inference engine has crashed.",
                        type="internal_error",
                        code=500,
                    )
                )
            )
        yield "data: [DONE]\n\n"

    # --------------------------------------------------------------- chat

    @app.post("/v1/chat/completions")
    async def create_chat_completion(request: p.ChatCompletionRequest, raw_request: Request):
        check_model(request.model)
        if tokenizer.chat_template is None:
            raise ValueError(
                f"`{model_name}` has no chat template, so it cannot serve chat "
                "completions. Use /v1/completions, or serve a chat model."
            )
        params = request.to_sampling_params()
        messages = [{"role": m.role, "content": m.text()} for m in request.messages]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception as exc:  # templates raise on e.g. unsupported roles
            raise ValueError(f"could not apply the chat template: {exc}") from exc

        response_id = p._id("chatcmpl")
        # The chat template already inserted the special tokens.
        engine.processor.process("validate", prompt, params, add_special_tokens=False)
        generator = engine.generate(
            prompt, params, request_id=response_id, add_special_tokens=False
        )

        if request.stream:
            return StreamingResponse(
                chat_stream(request, response_id, generator),
                media_type="text/event-stream",
                headers=_SSE_HEADERS,
            )

        async def collect() -> p.ChatCompletionResponse:
            async with aclosing(generator) as gen:
                outputs = [o async for o in gen if o.finished]
            output = outputs[0]
            return p.ChatCompletionResponse(
                id=response_id,
                model=model_name,
                choices=[
                    p.ChatChoice(
                        message=p.ChatResponseMessage(content=output.text),
                        logprobs=_chat_logprobs(output.logprobs),
                        finish_reason=output.finish_reason,
                        stop_reason=output.stop_reason,
                    )
                ],
                usage=_usage([output]),
            )

        return await _cancel_on_disconnect(raw_request, collect())

    async def chat_stream(
        request: p.ChatCompletionRequest, response_id: str, generator: AsyncGenerator
    ) -> AsyncGenerator[str, None]:
        def chunk(**choice) -> str:
            return _sse(
                p.ChatCompletionChunk(
                    id=response_id,
                    model=model_name,
                    choices=[p.ChatStreamChoice(**choice)],
                )
            )

        final: Optional[RequestOutput] = None
        try:
            yield chunk(delta=p.DeltaMessage(role="assistant", content=""))
            async with aclosing(generator) as gen:
                async for output in gen:
                    if output.finished:
                        final = output
                    if not (output.delta_text or output.finished or output.delta_logprobs):
                        continue
                    yield chunk(
                        delta=p.DeltaMessage(content=output.delta_text or None),
                        logprobs=_chat_logprobs(output.delta_logprobs),
                        finish_reason=output.finish_reason,
                        stop_reason=output.stop_reason,
                    )
            if request.include_usage and final is not None:
                yield _sse(
                    p.ChatCompletionChunk(
                        id=response_id, model=model_name, choices=[], usage=_usage([final])
                    )
                )
        except EngineDeadError:
            yield _sse(
                p.ErrorResponse(
                    error=p.ErrorInfo(
                        message="The inference engine has crashed.",
                        type="internal_error",
                        code=500,
                    )
                )
            )
        yield "data: [DONE]\n\n"

    return app
