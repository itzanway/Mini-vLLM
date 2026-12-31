"""Request objects that cross the frontend <-> engine-core boundary, and the
scheduler-side state of a request."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Optional, Union

import torch

from mini_vllm.sampling_params import SamplingParams


class RequestStatus(enum.Enum):
    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    FINISHED_STOPPED = enum.auto()
    FINISHED_LENGTH = enum.auto()
    FINISHED_ABORTED = enum.auto()

    @property
    def finished(self) -> bool:
        return self in _FINISH_REASON

    @property
    def finish_reason(self) -> Optional[str]:
        return _FINISH_REASON.get(self)


_FINISH_REASON = {
    RequestStatus.FINISHED_STOPPED: "stop",
    RequestStatus.FINISHED_LENGTH: "length",
    RequestStatus.FINISHED_ABORTED: "abort",
}


@dataclass
class EngineCoreRequest:
    """What the frontend hands to the engine core: already tokenized."""

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    arrival_time: float = field(default_factory=time.monotonic)


@dataclass
class TokenLogprobs:
    """Log-probability of one sampled token plus the top alternatives."""

    token_id: int
    logprob: float
    top: list[tuple[int, float]] = field(default_factory=list)


@dataclass
class EngineCoreOutput:
    """What the engine core emits for a request after one step."""

    request_id: str
    new_token_ids: list[int]
    finish_reason: Optional[str] = None
    stop_reason: Union[None, int, str] = None
    logprobs: Optional[list[TokenLogprobs]] = None
    num_cached_tokens: int = 0

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


class Request:
    """Scheduler-side state of one in-flight request."""

    def __init__(self, core_request: EngineCoreRequest, eos_token_ids: frozenset[int]):
        self.request_id = core_request.request_id
        self.sampling_params = core_request.sampling_params
        self.arrival_time = core_request.arrival_time
        self.eos_token_ids = eos_token_ids

        self.prompt_token_ids = core_request.prompt_token_ids
        self.num_prompt_tokens = len(self.prompt_token_ids)
        self.output_token_ids: list[int] = []
        # prompt + output; what the model runner slices its inputs from.
        self.all_token_ids: list[int] = list(self.prompt_token_ids)

        self.status = RequestStatus.WAITING
        self.stop_reason: Union[None, int, str] = None

        # --- KV cache bookkeeping (owned by the KVCacheManager) ---
        # How many leading tokens already have their K/V in the cache.
        self.num_computed_tokens = 0
        # Physical block ids, in logical order (the request's "block table").
        self.block_ids: list[int] = []
        # Chained hashes of this request's *full* blocks (prefix caching).
        self.block_hashes: list[bytes] = []
        # How many of this request's full blocks were offered to the cache.
        self.num_hashed_blocks = 0
        # Tokens served from the prefix cache the first time it was scheduled.
        self.num_cached_tokens = 0
        self.num_preemptions = 0

        seed = self.sampling_params.seed
        self.generator: Optional[torch.Generator] = None
        if seed is not None:
            self.generator = torch.Generator(device="cpu").manual_seed(seed)

    @property
    def num_tokens(self) -> int:
        return len(self.all_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def max_tokens(self) -> int:
        assert self.sampling_params.max_tokens is not None
        return self.sampling_params.max_tokens

    @property
    def finished(self) -> bool:
        return self.status.finished

    def append_output_token(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)
        self.all_token_ids.append(token_id)

    def __repr__(self) -> str:
        return (
            f"Request(id={self.request_id!r}, status={self.status.name}, "
            f"tokens={self.num_tokens}, computed={self.num_computed_tokens})"
        )
