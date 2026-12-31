from mini_vllm.engine.detokenizer import IncrementalDetokenizer
from mini_vllm.engine.output_processor import OutputProcessor
from mini_vllm.request import EngineCoreOutput, EngineCoreRequest
from mini_vllm.sampling_params import SamplingParams


class ByteTokenizer:
    """One token per UTF-8 byte: the worst case for streaming."""

    def decode(self, token_ids, **_):
        return bytes(token_ids).decode("utf-8", errors="replace")


def test_detokenizer_waits_for_complete_characters():
    detok = IncrementalDetokenizer(ByteTokenizer(), prompt_token_ids=list(b"hi"))
    text = "a é😀b"
    pieces = [detok.update([b]) for b in text.encode()]
    assert "".join(pieces) == text
    assert "\ufffd" not in "".join(pieces)
    # "é" is 2 bytes, "😀" is 4: only the last byte of each emits text.
    assert pieces == ["a", " ", "", "é", "", "", "", "😀", "b"]


def test_detokenizer_matches_full_decode(tokenizer):
    text = "Hello, wérld!\nnew line 😀"
    ids = tokenizer(text).input_ids
    detok = IncrementalDetokenizer(tokenizer, prompt_token_ids=[5, 6, 7])
    assert "".join(detok.update([i]) for i in ids) == tokenizer.decode(ids)


def stream(tokenizer, text, **params):
    """Feed ``text`` one token at a time, as the engine would. Returns the
    list of RequestOutputs and the ids the processor asked to abort."""
    processor = OutputProcessor(tokenizer)
    processor.add_request(EngineCoreRequest("r", [5, 6], SamplingParams(**params)))
    ids = tokenizer(text).input_ids
    outputs, aborted = [], []
    for i, token in enumerate(ids):
        finish = "length" if i == len(ids) - 1 else None
        outs, to_abort = processor.process_outputs([EngineCoreOutput("r", [token], finish)])
        outputs += outs
        aborted += to_abort
        if outs and outs[-1].finished:
            break
    return outputs, aborted, processor


def test_streams_deltas_and_cumulative_text(tokenizer):
    outputs, aborted, processor = stream(tokenizer, "hello")
    assert [o.delta_text for o in outputs] == list("hello")
    assert outputs[-1].text == "hello" and outputs[-1].finish_reason == "length"
    assert len(outputs[-1].token_ids) == 5
    assert outputs[-1].num_prompt_tokens == 2
    assert not aborted and not processor.request_states
    assert outputs[-1].metrics.e2e_latency >= outputs[-1].metrics.time_to_first_token >= 0


def test_stop_string_truncates_and_aborts(tokenizer):
    outputs, aborted, processor = stream(tokenizer, "one two END three", stop=["END", "zzz"])
    final = outputs[-1]
    assert final.finished and final.finish_reason == "stop" and final.stop_reason == "END"
    assert final.text == "one two "
    assert aborted == ["r"]  # the engine was still generating
    assert not processor.request_states
    # Nothing of the stop string was ever streamed.
    assert "".join(o.delta_text for o in outputs) == "one two "


def test_partial_stop_string_is_held_back_then_released(tokenizer):
    outputs, aborted, _ = stream(tokenizer, "an ENx", stop=["END"])
    streamed = [o.delta_text for o in outputs]
    # While unfinished, the last len("END") - 1 characters are withheld.
    assert "".join(streamed[:-1]) == "an E"[: len("an ENx") - 1 - 2]
    assert "".join(streamed) == "an ENx"
    assert outputs[-1].finish_reason == "length" and not aborted


def test_stop_on_the_last_token_does_not_abort(tokenizer):
    outputs, aborted, _ = stream(tokenizer, "abcEND", stop="END")
    assert outputs[-1].text == "abc" and outputs[-1].finish_reason == "stop"
    assert not aborted  # the engine had already finished the request


def test_logprob_entries_are_decoded(tokenizer):
    from mini_vllm.request import TokenLogprobs

    processor = OutputProcessor(tokenizer)
    processor.add_request(EngineCoreRequest("r", [5], SamplingParams(logprobs=2)))
    a, b = tokenizer("ab").input_ids
    lp = TokenLogprobs(token_id=a, logprob=-0.1, top=[(a, -0.1), (b, -2.5)])
    outs, _ = processor.process_outputs([EngineCoreOutput("r", [a], "length", logprobs=[lp])])
    entry = outs[0].logprobs[0]
    assert (entry.token, entry.logprob) == ("a", -0.1)
    assert entry.top == [("a", -0.1), ("b", -2.5)]


def test_outputs_of_unknown_requests_are_dropped(tokenizer):
    processor = OutputProcessor(tokenizer)
    assert processor.process_outputs([EngineCoreOutput("gone", [5], None)]) == ([], [])
