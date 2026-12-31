"""What the frontend yields to callers (mirrors ``vllm.outputs``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union


@dataclass
class LogprobEntry:
    """One generated token with its logprob and the top alternatives."""

    token_id: int
    token: str
    logprob: float
    top: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class RequestMetrics:
    arrival_time: float
    first_token_time: Optional[float] = None
    finished_time: Optional[float] = None

    @property
    def time_to_first_token(self) -> Optional[float]:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def e2e_latency(self) -> Optional[float]:
        if self.finished_time is None:
            return None
        return self.finished_time - self.arrival_time


@dataclass
class RequestOutput:
    """A streaming update for one request.

    ``text`` / ``token_ids`` are cumulative, ``delta_text`` /
    ``delta_token_ids`` / ``delta_logprobs`` hold only what is new since the
    previous update.
    """

    request_id: str
    text: str
    token_ids: list[int]
    delta_text: str
    delta_token_ids: list[int]
    finished: bool = False
    finish_reason: Optional[str] = None  # "stop" | "length" | "abort"
    stop_reason: Union[None, int, str] = None
    delta_logprobs: Optional[list[LogprobEntry]] = None
    logprobs: Optional[list[LogprobEntry]] = None
    num_prompt_tokens: int = 0
    num_cached_tokens: int = 0
    metrics: Optional[RequestMetrics] = None
