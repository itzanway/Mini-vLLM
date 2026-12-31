"""Batched token sampler.

Takes the last-position logits of every sequence that needs a token this step
and applies each request's own sampling parameters in a vectorised way:
repetition / presence / frequency penalties -> temperature -> top-k -> top-p -> sample (or argmax).
"""

from __future__ import annotations

from typing import Optional

import torch

from mini_vllm.core.scheduler import SampledToken
from mini_vllm.request import Request, TokenLogprobs


class Sampler:
    def __init__(self, seed: Optional[int] = None) -> None:
        # Engine-wide generator, used by requests that carry no seed of their
        # own. Kept on the CPU so results do not depend on the device.
        self.generator: Optional[torch.Generator] = None
        if seed is not None:
            self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def __call__(self, logits: torch.Tensor, requests: list[Request]) -> list[SampledToken]:
        """``logits`` is (N, vocab), row i belongs to ``requests[i]``."""
        logits = logits.float()
        device = logits.device
        params = [r.sampling_params for r in requests]

        for i, (request, p) in enumerate(zip(requests, params)):
            if p.repetition_penalty != 1.0:
                seen = torch.tensor(sorted(set(request.all_token_ids)), device=device)
                row = logits[i, seen]
                logits[i, seen] = torch.where(
                    row > 0, row / p.repetition_penalty, row * p.repetition_penalty
                )

            if (p.presence_penalty or p.frequency_penalty) and request.output_token_ids:
                generated, counts = torch.tensor(request.output_token_ids, device=device).unique(
                    return_counts=True
                )
                logits[i, generated] -= p.presence_penalty + p.frequency_penalty * counts.float()

        tokens = logits.argmax(dim=-1)  # greedy choice for every row

        random_rows = [i for i, p in enumerate(params) if not p.greedy]
        if random_rows:
            rows = torch.tensor(random_rows, device=device)
            probs, sorted_ids = self._filtered_probs(logits[rows], [params[i] for i in random_rows])
            choice = self._multinomial(probs, [requests[i] for i in random_rows])
            if sorted_ids is not None:
                choice = sorted_ids.gather(1, choice)
            tokens[rows] = choice.squeeze(1)

        token_ids = tokens.tolist()
        logprobs: list[Optional[TokenLogprobs]] = [None] * len(requests)
        lp_rows = [i for i, p in enumerate(params) if p.logprobs is not None]
        if lp_rows:
            # Log-probabilities of the model's distribution (before
            # temperature / top-k / top-p), as the OpenAI API reports them.
            all_logprobs = torch.log_softmax(logits[lp_rows], dim=-1)
            for j, i in enumerate(lp_rows):
                top = []
                if params[i].logprobs:
                    values, ids = all_logprobs[j].topk(params[i].logprobs)
                    top = list(zip(ids.tolist(), values.tolist()))
                logprobs[i] = TokenLogprobs(
                    token_id=token_ids[i],
                    logprob=all_logprobs[j, token_ids[i]].item(),
                    top=top,
                )

        return [SampledToken(t, lp) for t, lp in zip(token_ids, logprobs)]

    @staticmethod
    def _filtered_probs(
        logits: torch.Tensor, params
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Temperature, top-k and top-p. Returns probabilities and, if the
        rows had to be sorted, the token ids each sorted column maps to."""
        device = logits.device
        vocab = logits.shape[-1]
        temperature = torch.tensor([p.temperature for p in params], device=device)
        logits = logits / temperature[:, None]

        if all(p.top_k == 0 and p.top_p >= 1.0 for p in params):
            return torch.softmax(logits, dim=-1), None

        sorted_logits, sorted_ids = logits.sort(dim=-1, descending=True)

        top_k = torch.tensor([p.top_k or vocab for p in params], device=device)
        rank = torch.arange(vocab, device=device)[None, :]
        sorted_logits = sorted_logits.masked_fill(rank >= top_k[:, None], float("-inf"))

        # Nucleus: keep the smallest set of top tokens whose probability mass
        # reaches top_p. A token is dropped if the mass *before* it already
        # does, so the most likely token always survives.
        top_p = torch.tensor([p.top_p for p in params], device=device)
        probs = torch.softmax(sorted_logits, dim=-1)
        mass_before = probs.cumsum(dim=-1) - probs
        sorted_logits = sorted_logits.masked_fill(mass_before >= top_p[:, None], float("-inf"))
        return torch.softmax(sorted_logits, dim=-1), sorted_ids

    def _multinomial(self, probs: torch.Tensor, requests: list[Request]) -> torch.Tensor:
        if self.generator is None and all(r.generator is None for r in requests):
            return torch.multinomial(probs, num_samples=1)
        # Seeded sampling draws on the CPU, row by row, so that a request's
        # tokens do not depend on what else happens to be in the batch.
        probs_cpu = probs.cpu()
        choice = torch.empty((len(requests), 1), dtype=torch.long)
        for i, request in enumerate(requests):
            generator = request.generator or self.generator
            choice[i] = torch.multinomial(probs_cpu[i], 1, generator=generator)
        return choice.to(probs.device)
