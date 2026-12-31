"""Continuous-batching scheduler.

Every engine step the scheduler decides *which* requests run and *how many
tokens* each of them processes, subject to three limits:

* ``max_num_seqs``            -- sequences running at once,
* ``max_num_batched_tokens``  -- tokens processed in one step,
* the KV cache                -- every scheduled token needs a slot in a block.

Running requests are served first (first come, first served). Whatever budget
is left admits waiting requests, so a new request joins the batch on the very
next step and a finished one frees its slot immediately -- nobody waits for a
"batch" to complete. A long prompt that does not fit the token budget is
prefilled over several steps (chunked prefill). When the KV cache runs out,
the most recently admitted request is preempted: its blocks are freed and it
goes back to the front of the waiting queue to be recomputed later.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional

from mini_vllm.core.kv_cache_manager import KVCacheManager
from mini_vllm.request import (
    EngineCoreOutput,
    EngineCoreRequest,
    Request,
    RequestStatus,
    TokenLogprobs,
)


@dataclass
class ScheduledRequest:
    request: Request
    num_new_tokens: int  # tokens to run through the model this step

    @property
    def needs_sampling(self) -> bool:
        """True if this step reaches the end of the sequence."""
        r = self.request
        return r.num_computed_tokens + self.num_new_tokens == r.num_tokens


@dataclass
class SchedulerOutput:
    scheduled: list[ScheduledRequest] = field(default_factory=list)
    preempted: list[Request] = field(default_factory=list)

    @property
    def total_num_tokens(self) -> int:
        return sum(s.num_new_tokens for s in self.scheduled)


@dataclass
class SchedulerStats:
    num_running: int = 0
    num_waiting: int = 0
    kv_cache_usage: float = 0.0
    num_kv_blocks: int = 0
    num_cached_blocks: int = 0
    prefix_cache_queries: int = 0
    prefix_cache_hits: int = 0
    num_preemptions: int = 0


@dataclass
class SampledToken:
    token_id: int
    logprobs: Optional[TokenLogprobs] = None


class Scheduler:
    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        max_model_len: int,
        eos_token_ids: Iterable[int] = (),
    ) -> None:
        self.kv_cache_manager = kv_cache_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_model_len = max_model_len
        self.eos_token_ids = frozenset(eos_token_ids)

        self.requests: dict[str, Request] = {}
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.num_preemptions = 0

    # --------------------------------------------------------------- requests

    def add_request(self, core_request: EngineCoreRequest) -> None:
        if core_request.request_id in self.requests:
            raise ValueError(f"duplicate request id {core_request.request_id!r}")
        request = Request(core_request, self.eos_token_ids)
        self.requests[request.request_id] = request
        self.waiting.append(request)

    def finish_requests(
        self,
        request_ids: Iterable[str],
        status: RequestStatus = RequestStatus.FINISHED_ABORTED,
    ) -> list[str]:
        """Abort requests from outside the engine (client went away, stop
        string matched in the frontend, ...). Unknown ids are ignored."""
        finished = []
        for request_id in request_ids:
            request = self.requests.get(request_id)
            if request is None:
                continue
            if request.status == RequestStatus.RUNNING:
                self.running.remove(request)
            else:
                self.waiting.remove(request)
            request.status = status
            self._free_request(request)
            finished.append(request_id)
        return finished

    def _free_request(self, request: Request) -> None:
        self.kv_cache_manager.free(request)
        del self.requests[request.request_id]

    def has_unfinished_requests(self) -> bool:
        return bool(self.requests)

    # --------------------------------------------------------------- schedule

    def schedule(self) -> SchedulerOutput:
        kv = self.kv_cache_manager
        out = SchedulerOutput()
        token_budget = self.max_num_batched_tokens

        # 1. Requests that are already running go first, oldest first.
        index = 0
        while index < len(self.running) and token_budget > 0:
            request = self.running[index]
            num_new_tokens = min(request.num_tokens - request.num_computed_tokens, token_budget)
            allocated = True
            while not kv.allocate_slots(request, request.num_computed_tokens + num_new_tokens):
                # Out of KV cache: preempt the lowest-priority running request
                # (the one admitted last). It is never one already scheduled
                # in this step, since those sit in front of ``index``.
                victim = self.running.pop()
                self._preempt(victim)
                out.preempted.append(victim)
                if victim is request:
                    allocated = False
                    break
            if not allocated:
                break
            out.scheduled.append(ScheduledRequest(request, num_new_tokens))
            token_budget -= num_new_tokens
            index += 1

        # 2. Admit waiting requests with the remaining budget -- unless we
        #    just had to preempt, in which case memory is the bottleneck.
        if not out.preempted:
            while self.waiting and len(self.running) < self.max_num_seqs and token_budget > 0:
                request = self.waiting[0]
                computed_blocks = kv.get_computed_blocks(request)
                num_computed = len(computed_blocks) * kv.block_size
                num_new_tokens = min(request.num_tokens - num_computed, token_budget)
                if not kv.allocate_slots(request, num_computed + num_new_tokens, computed_blocks):
                    break  # no memory: keep FCFS order, try again next step

                self.waiting.popleft()
                if request.status == RequestStatus.WAITING:  # first admission
                    request.num_cached_tokens = num_computed
                kv.prefix_cache_queries += request.num_tokens
                kv.prefix_cache_hits += num_computed
                request.num_computed_tokens = num_computed
                request.status = RequestStatus.RUNNING
                self.running.append(request)
                out.scheduled.append(ScheduledRequest(request, num_new_tokens))
                token_budget -= num_new_tokens

        return out

    def _preempt(self, request: Request) -> None:
        self.kv_cache_manager.free(request)  # also resets num_computed_tokens
        request.status = RequestStatus.PREEMPTED
        request.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(request)

    # ----------------------------------------------------------------- update

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        sampled: dict[str, SampledToken],
    ) -> list[EngineCoreOutput]:
        """Advance request state after the model ran and collect what to send
        to the frontend."""
        outputs: list[EngineCoreOutput] = []
        for item in scheduler_output.scheduled:
            request = item.request
            request.num_computed_tokens += item.num_new_tokens
            self.kv_cache_manager.cache_full_blocks(request)

            token = sampled.get(request.request_id)
            if token is None:  # still prefilling
                continue
            request.append_output_token(token.token_id)
            self._check_stop(request, token.token_id)

            outputs.append(
                EngineCoreOutput(
                    request_id=request.request_id,
                    new_token_ids=[token.token_id],
                    finish_reason=request.status.finish_reason,
                    stop_reason=request.stop_reason,
                    logprobs=[token.logprobs] if token.logprobs else None,
                    num_cached_tokens=request.num_cached_tokens,
                )
            )
            if request.finished:
                self.running.remove(request)
                self._free_request(request)
        return outputs

    def _check_stop(self, request: Request, token_id: int) -> None:
        params = request.sampling_params
        if not params.ignore_eos and token_id in request.eos_token_ids:
            request.status = RequestStatus.FINISHED_STOPPED
        elif token_id in params.stop_token_ids:
            request.status = RequestStatus.FINISHED_STOPPED
            request.stop_reason = token_id
        elif (
            request.num_output_tokens >= request.max_tokens
            or request.num_tokens >= self.max_model_len
        ):
            request.status = RequestStatus.FINISHED_LENGTH

    # ------------------------------------------------------------------ stats

    def make_stats(self) -> SchedulerStats:
        kv = self.kv_cache_manager
        return SchedulerStats(
            num_running=len(self.running),
            num_waiting=len(self.waiting),
            kv_cache_usage=kv.usage,
            num_kv_blocks=kv.num_blocks,
            num_cached_blocks=kv.num_cached_blocks,
            prefix_cache_queries=kv.prefix_cache_queries,
            prefix_cache_hits=kv.prefix_cache_hits,
            num_preemptions=self.num_preemptions,
        )
