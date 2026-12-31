"""The engine core: scheduler + model runner behind one ``step()``.

``EngineCore`` is synchronous and single threaded. ``BackgroundEngineCore``
runs it in a dedicated thread so the model never blocks the API server's
event loop (vLLM uses a separate process and ZMQ for the same purpose).
"""

from __future__ import annotations

import dataclasses
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from mini_vllm.config import EngineConfig
from mini_vllm.core.kv_cache_manager import KVCacheManager
from mini_vllm.core.scheduler import Scheduler, SchedulerStats
from mini_vllm.request import EngineCoreOutput, EngineCoreRequest
from mini_vllm.worker.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_THROUGHPUT_WINDOW_S = 5.0


@dataclass
class EngineStats:
    scheduler: SchedulerStats = field(default_factory=SchedulerStats)
    num_steps: int = 0
    prompt_tokens_total: int = 0  # tokens run through prefill
    generation_tokens_total: int = 0
    generation_tokens_per_second: float = 0.0  # over the last few seconds
    last_batch_size: int = 0
    last_batch_tokens: int = 0


class EngineCore:
    def __init__(
        self,
        config: EngineConfig,
        eos_token_ids: Iterable[int] = (),
        model_runner: Optional[ModelRunner] = None,
    ) -> None:
        self.config = config
        self.model_runner = model_runner or ModelRunner(config)
        self.max_model_len = self.model_runner.max_model_len
        self.scheduler = Scheduler(
            kv_cache_manager=KVCacheManager(
                num_blocks=self.model_runner.num_kv_blocks,
                block_size=config.block_size,
                enable_prefix_caching=config.enable_prefix_caching,
            ),
            max_num_seqs=config.max_num_seqs,
            max_num_batched_tokens=config.max_num_batched_tokens,
            max_model_len=self.max_model_len,
            eos_token_ids=set(eos_token_ids) | self.model_runner.eos_token_ids,
        )

        self._stats_lock = threading.Lock()
        self._num_steps = 0
        self._prompt_tokens = 0
        self._generation_tokens = 0
        self._last_batch = (0, 0)
        self._recent: deque[tuple[float, int]] = deque()  # (time, tokens generated)

    def add_request(self, request: EngineCoreRequest) -> None:
        if not request.prompt_token_ids:
            raise ValueError("the prompt must contain at least one token")
        if len(request.prompt_token_ids) >= self.max_model_len:
            raise ValueError(
                f"the prompt has {len(request.prompt_token_ids)} tokens, the "
                f"model's context length is {self.max_model_len}"
            )
        room = self.max_model_len - len(request.prompt_token_ids)
        params = request.sampling_params
        if params.max_tokens is None or params.max_tokens > room:
            # The frontend's Processor rejects over-long requests with a clear
            # error; here we only make sure the engine itself stays in bounds.
            request.sampling_params = dataclasses.replace(params, max_tokens=room)
        self.scheduler.add_request(request)

    def abort_requests(self, request_ids: Iterable[str]) -> None:
        self.scheduler.finish_requests(request_ids)

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished_requests()

    def step(self) -> list[EngineCoreOutput]:
        """schedule -> execute -> update. One call advances every scheduled
        request by one token (or one prefill chunk)."""
        if not self.scheduler.has_unfinished_requests():
            return []
        scheduler_output = self.scheduler.schedule()
        if not scheduler_output.scheduled:
            return []
        sampled = self.model_runner.execute_model(scheduler_output)
        outputs = self.scheduler.update_from_output(scheduler_output, sampled)

        now = time.monotonic()
        with self._stats_lock:
            self._num_steps += 1
            self._generation_tokens += len(outputs)
            self._prompt_tokens += scheduler_output.total_num_tokens - len(sampled)
            self._last_batch = (
                len(scheduler_output.scheduled),
                scheduler_output.total_num_tokens,
            )
            self._recent.append((now, len(outputs)))
            self._trim_recent(now)
        return outputs

    def _trim_recent(self, now: float) -> None:
        while self._recent and now - self._recent[0][0] > _THROUGHPUT_WINDOW_S:
            self._recent.popleft()

    def get_stats(self) -> EngineStats:
        """Safe to call from any thread."""
        now = time.monotonic()
        with self._stats_lock:
            self._trim_recent(now)
            tokens = sum(n for _, n in self._recent)
            span = now - self._recent[0][0] if self._recent else 0.0
            return EngineStats(
                scheduler=self.scheduler.make_stats(),
                num_steps=self._num_steps,
                prompt_tokens_total=self._prompt_tokens,
                generation_tokens_total=self._generation_tokens,
                generation_tokens_per_second=tokens / max(span, 1.0),
                last_batch_size=self._last_batch[0],
                last_batch_tokens=self._last_batch[1],
            )


class BackgroundEngineCore:
    """Runs an :class:`EngineCore` busy loop in its own thread.

    Requests and aborts arrive through a thread-safe queue and are applied
    between steps; outputs are handed to ``output_callback`` (called from the
    engine thread).
    """

    def __init__(
        self,
        core: EngineCore,
        output_callback: Callable[[list[EngineCoreOutput]], None],
        error_callback: Callable[[BaseException], None],
    ) -> None:
        self.core = core
        self._output_callback = output_callback
        self._error_callback = error_callback
        self._inbox: queue.Queue[tuple[str, object]] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="engine-core", daemon=True)
        self.dead = False

    def start(self) -> None:
        self._thread.start()

    def add_request(self, request: EngineCoreRequest) -> None:
        self._inbox.put(("add", request))

    def abort_requests(self, request_ids: list[str]) -> None:
        self._inbox.put(("abort", request_ids))

    def shutdown(self) -> None:
        self._inbox.put(("shutdown", None))
        if self._thread.is_alive():
            self._thread.join(timeout=10)

    def _run(self) -> None:
        try:
            while True:
                # Sleep while there is nothing to do, otherwise just drain.
                block = not self.core.has_unfinished_requests()
                while True:
                    try:
                        op, payload = self._inbox.get(block=block)
                    except queue.Empty:
                        break
                    block = False
                    if op == "shutdown":
                        return
                    if op == "add":
                        self.core.add_request(payload)
                    elif op == "abort":
                        self.core.abort_requests(payload)
                outputs = self.core.step()
                if outputs:
                    self._output_callback(outputs)
        except BaseException as exc:  # noqa: BLE001 - reported to the frontend
            logger.exception("engine core died")
            self.dead = True
            self._error_callback(exc)
