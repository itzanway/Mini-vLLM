"""The asyncio frontend: concurrent streams, cancellation, engine failure."""

import asyncio

import pytest

from conftest import make_core, make_tokenizer
from mini_vllm.engine.async_llm import AsyncLLM, EngineDeadError
from mini_vllm.sampling_params import SamplingParams


def make_engine(**engine_args):
    core, _ = make_core("gpt2", **engine_args)
    return AsyncLLM(core.config, tokenizer=make_tokenizer(), engine_core=core)


async def collect(engine, prompt, **params):
    params = SamplingParams(temperature=0.0, ignore_eos=True, **params)
    outputs = [o async for o in engine.generate(prompt, params)]
    assert outputs[-1].finished and not any(o.finished for o in outputs[:-1])
    assert "".join(o.delta_text for o in outputs) == outputs[-1].text
    return outputs[-1]


def test_concurrent_requests_match_solo_runs():
    prompts = ["alpha", "a much longer prompt than the others", "c"]

    async def main():
        engine = make_engine(max_num_seqs=2)  # forces one request to wait
        try:
            solo = [await collect(engine, p, max_tokens=12) for p in prompts]
            together = await asyncio.gather(*(collect(engine, p, max_tokens=12) for p in prompts))
            assert [o.text for o in together] == [o.text for o in solo]
            assert all(o.finish_reason == "length" for o in together)
            assert engine.metrics.finished == {"length": 6}
            assert engine.metrics.generation_tokens == 72
        finally:
            engine.shutdown()

    asyncio.run(main())


def test_cancelling_a_stream_aborts_the_request():
    async def main():
        engine = make_engine()
        kv = engine.engine_core.scheduler.kv_cache_manager
        try:
            params = SamplingParams(max_tokens=100, ignore_eos=True)

            async def consume():
                async for _ in engine.generate("endless", params):
                    pass

            task = asyncio.create_task(consume())
            while engine.get_stats().generation_tokens_total < 5:
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            for _ in range(200):
                if kv.num_free_blocks == kv.num_blocks:
                    break
                await asyncio.sleep(0.005)
            assert kv.num_free_blocks == kv.num_blocks
            assert engine.get_stats().generation_tokens_total < 100
            assert engine.metrics.finished == {"abort": 1}
            # The engine keeps serving.
            assert (await collect(engine, "next", max_tokens=3)).finish_reason == "length"
        finally:
            engine.shutdown()

    asyncio.run(main())


def test_invalid_request_raises_before_reaching_the_engine():
    async def main():
        engine = make_engine(max_model_len=32)
        try:
            with pytest.raises(ValueError, match="context length"):
                await collect(engine, "x" * 40, max_tokens=4)
            assert not engine.output_processor.request_states
            assert (await collect(engine, "ok", max_tokens=2)).finish_reason == "length"
        finally:
            engine.shutdown()

    asyncio.run(main())


def test_engine_failure_reaches_waiting_clients():
    async def main():
        engine = make_engine()

        def explode(_):
            raise RuntimeError("out of memory")

        engine.engine_core.model_runner.execute_model = explode
        with pytest.raises(EngineDeadError):
            await collect(engine, "boom", max_tokens=4)
        assert not engine.is_running
        with pytest.raises(EngineDeadError):
            await collect(engine, "again", max_tokens=4)
        engine.shutdown()

    asyncio.run(main())
