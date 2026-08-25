"""Response-parsing tests — no model weights, no torch needed.

These cover the defensive path: if processor.parse_response disappears or
changes shape in a future transformers release, output must degrade, not crash.
"""

from __future__ import annotations

from gemma_infer.engine import _normalise_parsed, _strip_tags


def test_normalise_handles_the_shapes_parse_response_may_return():
    assert _normalise_parsed("plain") == ("plain", None)
    assert _normalise_parsed({"content": "hi", "thinking": "hmm"}) == ("hi", "hmm")
    assert _normalise_parsed([{"text": "hi"}]) == ("hi", None)
    assert _normalise_parsed(None) == (None, None)
    assert _normalise_parsed([]) == (None, None)


def test_normalise_reads_object_attributes_too():
    class Parsed:
        content = "answer"
        reasoning_content = "because"

    assert _normalise_parsed(Parsed()) == ("answer", "because")


def test_strip_tags_separates_thinking_and_drops_special_tokens():
    raw = "<think>step one\nstep two</think>The answer is 42.<end_of_turn>"
    text, thinking = _strip_tags(raw)
    assert text == "The answer is 42."
    assert thinking == "step one\nstep two"


def test_strip_tags_handles_gemma4_pipe_style_tokens():
    # Gemma 4 spells its specials <|turn>, <turn|>, <|think|>.
    raw = "<|think|>weigh the options<|end_of_think|>The answer is 42.<turn|>"
    text, thinking = _strip_tags(raw)
    assert text == "The answer is 42."
    assert thinking == "weigh the options"


def test_strip_tags_leaves_ordinary_text_alone():
    text, thinking = _strip_tags("Use `a < b` and 2 > 1.")
    assert text == "Use `a < b` and 2 > 1."
    assert thinking is None
