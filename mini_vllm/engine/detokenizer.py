"""Incremental detokenization.

Decoding tokens one at a time is wrong for most tokenizers: a multi-byte
UTF-8 character can span several tokens, and SentencePiece-style tokenizers
drop a word's leading space when the token is decoded on its own. Instead we
re-decode a small sliding window and emit only the text that became stable.
"""

from __future__ import annotations

# Prompt tokens kept as left context for the first generated token.
_CONTEXT_TOKENS = 4
_REPLACEMENT_CHAR = "\ufffd"


class IncrementalDetokenizer:
    def __init__(
        self, tokenizer, prompt_token_ids: list[int], skip_special_tokens: bool = True
    ) -> None:
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.token_ids = list(prompt_token_ids[-_CONTEXT_TOKENS:])
        # token_ids[prefix_offset:read_offset] is text already emitted that is
        # kept as decoding context; everything from read_offset on is pending.
        self.prefix_offset = 0
        self.read_offset = len(self.token_ids)

    def _decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=self.skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def decode_token(self, token_id: int) -> str:
        """Single-token text, for logprob reporting only."""
        return self.tokenizer.decode(
            [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def update(self, new_token_ids: list[int]) -> str:
        """Feed newly generated tokens, get back the newly readable text."""
        self.token_ids.extend(new_token_ids)
        prefix_text = self._decode(self.token_ids[self.prefix_offset : self.read_offset])
        full_text = self._decode(self.token_ids[self.prefix_offset :])
        if len(full_text) > len(prefix_text) and not full_text.endswith(_REPLACEMENT_CHAR):
            self.prefix_offset = self.read_offset
            self.read_offset = len(self.token_ids)
            return full_text[len(prefix_text) :]
        # Incomplete character (or nothing printable yet): wait for more tokens.
        return ""
