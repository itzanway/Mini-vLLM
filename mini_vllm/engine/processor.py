"""Input processing: prompt -> validated, tokenized ``EngineCoreRequest``."""

from __future__ import annotations

import copy
import time
from typing import Optional, Union

from mini_vllm.request import EngineCoreRequest
from mini_vllm.sampling_params import SamplingParams

PromptType = Union[str, list[int]]


class Processor:
    def __init__(self, tokenizer, max_model_len: int) -> None:
        self.tokenizer = tokenizer
        self.max_model_len = max_model_len

    def tokenize(self, prompt: PromptType, add_special_tokens: bool = True) -> list[int]:
        if isinstance(prompt, str):
            token_ids = self.tokenizer(prompt, add_special_tokens=add_special_tokens).input_ids
        else:
            token_ids = list(prompt)
            vocab_size = len(self.tokenizer)
            if any(not isinstance(t, int) or not 0 <= t < vocab_size for t in token_ids):
                raise ValueError("prompt contains token ids outside the vocabulary")
        if not token_ids:
            # An empty prompt still needs one token for the model to run on.
            start = self.tokenizer.bos_token_id
            if start is None:
                start = self.tokenizer.eos_token_id
            if start is None:
                raise ValueError("the prompt is empty")
            token_ids = [start]
        return token_ids

    def process(
        self,
        request_id: str,
        prompt: PromptType,
        params: SamplingParams,
        add_special_tokens: bool = True,
        arrival_time: Optional[float] = None,
    ) -> EngineCoreRequest:
        token_ids = self.tokenize(prompt, add_special_tokens)
        room = self.max_model_len - len(token_ids)
        if room < 1:
            raise ValueError(
                f"The prompt has {len(token_ids)} tokens, but the model's "
                f"context length is {self.max_model_len} tokens and at least "
                "one must be left for the completion."
            )
        params = copy.copy(params)
        if params.max_tokens is None:
            params.max_tokens = room
        elif params.max_tokens > room:
            raise ValueError(
                f"The prompt has {len(token_ids)} tokens and max_tokens is "
                f"{params.max_tokens}, together more than the model's context "
                f"length of {self.max_model_len} tokens. Reduce the prompt or "
                "max_tokens."
            )
        return EngineCoreRequest(
            request_id=request_id,
            prompt_token_ids=token_ids,
            sampling_params=params,
            arrival_time=time.monotonic() if arrival_time is None else arrival_time,
        )
