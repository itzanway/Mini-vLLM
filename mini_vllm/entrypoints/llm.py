"""``LLM``: synchronous, offline batch inference (mirrors ``vllm.LLM``).

Drives the engine core directly in the calling thread: all prompts are
submitted at once and the scheduler batches them continuously.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

from mini_vllm.config import EngineConfig
from mini_vllm.engine.core import EngineCore
from mini_vllm.engine.output_processor import OutputProcessor
from mini_vllm.engine.processor import Processor, PromptType
from mini_vllm.engine.tokenizer import load_tokenizer
from mini_vllm.outputs import RequestOutput
from mini_vllm.sampling_params import SamplingParams


class LLM:
    def __init__(
        self,
        model: str = "gpt2",
        *,
        tokenizer=None,
        engine_core: Optional[EngineCore] = None,
        **engine_args,
    ) -> None:
        self.config = EngineConfig(model=model, **engine_args)
        self.tokenizer = tokenizer or load_tokenizer(model)
        eos = self.tokenizer.eos_token_id
        self.engine_core = engine_core or EngineCore(
            self.config, eos_token_ids=[] if eos is None else [eos]
        )
        self.processor = Processor(self.tokenizer, self.engine_core.max_model_len)
        self.output_processor = OutputProcessor(self.tokenizer)
        self._request_counter = 0

    def get_tokenizer(self):
        return self.tokenizer

    def generate(
        self,
        prompts: Union[PromptType, Sequence[PromptType]],
        sampling_params: Union[None, SamplingParams, Sequence[SamplingParams]] = None,
        add_special_tokens: bool = True,
    ) -> list[RequestOutput]:
        """Generate completions for ``prompts`` (text or token ids). Returns
        one final :class:`RequestOutput` per prompt, in input order."""
        if isinstance(prompts, str) or (
            isinstance(prompts, list) and prompts and isinstance(prompts[0], int)
        ):
            prompts = [prompts]
        if sampling_params is None:
            sampling_params = SamplingParams()
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        if len(sampling_params) != len(prompts):
            raise ValueError("need one SamplingParams per prompt")

        # Validate everything before anything is submitted.
        requests = []
        for prompt, params in zip(prompts, sampling_params):
            request_id = f"offline-{self._request_counter}"
            self._request_counter += 1
            requests.append(self.processor.process(request_id, prompt, params, add_special_tokens))
        for request in requests:
            self.output_processor.add_request(request)
            self.engine_core.add_request(request)

        final: dict[str, RequestOutput] = {}
        while len(final) < len(requests):
            outputs = self.engine_core.step()
            request_outputs, to_abort = self.output_processor.process_outputs(outputs)
            self.engine_core.abort_requests(to_abort)
            for output in request_outputs:
                if output.finished:
                    final[output.request_id] = output
        return [final[r.request_id] for r in requests]

    def chat(
        self,
        messages: Union[list[dict], Sequence[list[dict]]],
        sampling_params: Union[None, SamplingParams, Sequence[SamplingParams]] = None,
    ) -> list[RequestOutput]:
        """Like :meth:`generate`, for one or several chat conversations. Needs
        a tokenizer with a chat template."""
        if messages and isinstance(messages[0], dict):
            messages = [messages]
        prompts = [
            self.tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            for conversation in messages
        ]
        # The chat template already contains the special tokens.
        return self.generate(prompts, sampling_params, add_special_tokens=False)
