"""``AsyncLLM``: the asyncio frontend of the engine, used by the API server.

::

    generate() --Processor--> EngineCoreRequest --> [engine thread: EngineCore]
        ^                                                     |
        +---- per-request queue <-- OutputProcessor <-- EngineCoreOutput
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import AsyncGenerator, Optional

from mini_vllm.config import EngineConfig
from mini_vllm.engine.core import BackgroundEngineCore, EngineCore, EngineStats
from mini_vllm.engine.output_processor import OutputProcessor
from mini_vllm.engine.processor import Processor, PromptType
from mini_vllm.engine.tokenizer import load_tokenizer
from mini_vllm.metrics import RequestMetricsRecorder
from mini_vllm.outputs import RequestOutput
from mini_vllm.request import EngineCoreOutput
from mini_vllm.sampling_params import SamplingParams

logger = logging.getLogger(__name__)


class EngineDeadError(RuntimeError):
    """The engine loop crashed; the server cannot serve requests any more."""


class AsyncLLM:
    def __init__(
        self,
        config: EngineConfig,
        tokenizer=None,
        engine_core: Optional[EngineCore] = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer or load_tokenizer(config.model)
        eos = self.tokenizer.eos_token_id
        self.engine_core = engine_core or EngineCore(
            config, eos_token_ids=[] if eos is None else [eos]
        )
        self.max_model_len = self.engine_core.max_model_len
        self.processor = Processor(self.tokenizer, self.max_model_len)
        self.output_processor = OutputProcessor(self.tokenizer)
        self.metrics = RequestMetricsRecorder()

        self._queues: dict[str, asyncio.Queue] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._dead_error: Optional[BaseException] = None
        self._background = BackgroundEngineCore(
            self.engine_core,
            output_callback=self._outputs_from_engine_thread,
            error_callback=self._error_from_engine_thread,
        )
        self._background.start()

    # ------------------------------------------------------------- public API

    @property
    def is_running(self) -> bool:
        return self._dead_error is None

    def get_stats(self) -> EngineStats:
        return self.engine_core.get_stats()

    async def generate(
        self,
        prompt: PromptType,
        sampling_params: SamplingParams,
        request_id: Optional[str] = None,
        add_special_tokens: bool = True,
    ) -> AsyncGenerator[RequestOutput, None]:
        """Submit a request and stream its outputs.

        Closing or cancelling the generator (e.g. the client disconnected)
        aborts the request and frees its KV cache right away.
        """
        if self._dead_error is not None:
            raise EngineDeadError("the engine is dead") from self._dead_error
        self._loop = asyncio.get_running_loop()

        request_id = request_id or uuid.uuid4().hex
        request = self.processor.process(request_id, prompt, sampling_params, add_special_tokens)
        self.output_processor.add_request(request)
        out_queue: asyncio.Queue = asyncio.Queue()
        self._queues[request_id] = out_queue
        self._background.add_request(request)

        finished = False
        try:
            while not finished:
                output = await out_queue.get()
                if isinstance(output, BaseException):
                    raise EngineDeadError("the engine died") from output
                finished = output.finished
                if finished:
                    self.metrics.record(output)
                yield output
        finally:
            self._queues.pop(request_id, None)
            if not finished:
                self.abort(request_id)
                self.metrics.record_abort()

    def abort(self, request_id: str) -> None:
        self.output_processor.abort_request(request_id)
        self._background.abort_requests([request_id])

    def shutdown(self) -> None:
        self._background.shutdown()

    # ------------------------------------------------- engine thread -> loop

    def _outputs_from_engine_thread(self, outputs: list[EngineCoreOutput]) -> None:
        try:
            self._loop.call_soon_threadsafe(self._handle_outputs, outputs)
        except RuntimeError:  # the event loop is gone: the server is shutting down
            pass

    def _error_from_engine_thread(self, error: BaseException) -> None:
        self._dead_error = error
        try:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._handle_error, error)
        except RuntimeError:
            pass

    def _handle_outputs(self, outputs: list[EngineCoreOutput]) -> None:
        request_outputs, to_abort = self.output_processor.process_outputs(outputs)
        if to_abort:  # stop string matched: the engine does not know yet
            self._background.abort_requests(to_abort)
        for output in request_outputs:
            out_queue = self._queues.get(output.request_id)
            if out_queue is not None:
                out_queue.put_nowait(output)

    def _handle_error(self, error: BaseException) -> None:
        self._dead_error = error
        for out_queue in self._queues.values():
            out_queue.put_nowait(error)
