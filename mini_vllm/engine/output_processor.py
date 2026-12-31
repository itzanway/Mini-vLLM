"""Output processing: ``EngineCoreOutput`` (token ids) -> ``RequestOutput``
(text). Runs in the frontend, like in vLLM: detokenization and stop-string
matching never slow down the engine loop."""

from __future__ import annotations

import time
from typing import Optional

from mini_vllm.engine.detokenizer import IncrementalDetokenizer
from mini_vllm.outputs import LogprobEntry, RequestMetrics, RequestOutput
from mini_vllm.request import EngineCoreOutput, EngineCoreRequest


class RequestState:
    def __init__(self, tokenizer, request: EngineCoreRequest) -> None:
        params = request.sampling_params
        self.request_id = request.request_id
        self.num_prompt_tokens = len(request.prompt_token_ids)
        self.detokenizer = IncrementalDetokenizer(
            tokenizer, request.prompt_token_ids, params.skip_special_tokens
        )
        self.stop: list[str] = list(params.stop)
        # While streaming, hold back enough characters that a stop string
        # arriving in pieces is never partially sent to the client.
        self.stop_buffer_len = max((len(s) for s in self.stop), default=1) - 1
        self.want_logprobs = params.logprobs is not None

        self.text = ""
        self.num_sent_chars = 0
        self.token_ids: list[int] = []
        self.logprobs: Optional[list[LogprobEntry]] = [] if self.want_logprobs else None
        self.metrics = RequestMetrics(arrival_time=request.arrival_time)

    def _find_stop(self, num_new_chars: int) -> Optional[tuple[str, int]]:
        """Earliest stop string in the text, searching only where the new
        characters could have completed one."""
        best: Optional[tuple[str, int]] = None
        for stop in self.stop:
            start = max(len(self.text) - num_new_chars - len(stop) + 1, 0)
            index = self.text.find(stop, start)
            if index != -1 and (best is None or index < best[1]):
                best = (stop, index)
        return best

    def update(self, output: EngineCoreOutput) -> tuple[RequestOutput, bool]:
        """Returns the update for the client and whether the engine must be
        told to abort the request (a stop string matched)."""
        now = time.monotonic()
        if self.metrics.first_token_time is None:
            self.metrics.first_token_time = now

        self.token_ids.extend(output.new_token_ids)
        delta = self.detokenizer.update(output.new_token_ids)
        self.text += delta

        delta_logprobs = None
        if self.want_logprobs and output.logprobs:
            decode = self.detokenizer.decode_token
            delta_logprobs = [
                LogprobEntry(
                    token_id=lp.token_id,
                    token=decode(lp.token_id),
                    logprob=lp.logprob,
                    top=[(decode(t), v) for t, v in lp.top],
                )
                for lp in output.logprobs
            ]
            self.logprobs.extend(delta_logprobs)

        finish_reason, stop_reason = output.finish_reason, output.stop_reason
        abort = False
        if self.stop and delta:
            match = self._find_stop(len(delta))
            if match is not None:
                stop_reason, index = match
                self.text = self.text[:index]
                # The engine may not have finished the request itself.
                abort = finish_reason is None
                finish_reason = "stop"

        finished = finish_reason is not None
        send_upto = len(self.text)
        if not finished:
            send_upto = max(send_upto - self.stop_buffer_len, 0)
        delta_text = self.text[self.num_sent_chars : send_upto]
        self.num_sent_chars = max(self.num_sent_chars, send_upto)
        if finished:
            self.metrics.finished_time = now

        return (
            RequestOutput(
                request_id=self.request_id,
                text=self.text,
                token_ids=list(self.token_ids),
                delta_text=delta_text,
                delta_token_ids=list(output.new_token_ids),
                finished=finished,
                finish_reason=finish_reason,
                stop_reason=stop_reason,
                delta_logprobs=delta_logprobs,
                logprobs=self.logprobs,
                num_prompt_tokens=self.num_prompt_tokens,
                num_cached_tokens=output.num_cached_tokens,
                metrics=self.metrics,
            ),
            abort,
        )


class OutputProcessor:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.request_states: dict[str, RequestState] = {}

    def add_request(self, request: EngineCoreRequest) -> None:
        if request.request_id in self.request_states:
            raise ValueError(f"duplicate request id {request.request_id!r}")
        self.request_states[request.request_id] = RequestState(self.tokenizer, request)

    def abort_request(self, request_id: str) -> None:
        self.request_states.pop(request_id, None)

    def process_outputs(
        self, outputs: list[EngineCoreOutput]
    ) -> tuple[list[RequestOutput], list[str]]:
        """Returns the updates for clients and the ids of requests the engine
        must abort because a stop string matched."""
        request_outputs: list[RequestOutput] = []
        to_abort: list[str] = []
        for output in outputs:
            state = self.request_states.get(output.request_id)
            if state is None:  # aborted while this output was in flight
                continue
            request_output, abort = state.update(output)
            if abort:
                to_abort.append(output.request_id)
            if request_output.finished:
                del self.request_states[output.request_id]
            request_outputs.append(request_output)
        return request_outputs, to_abort
