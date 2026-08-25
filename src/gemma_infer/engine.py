"""The single inference path shared by every modality.

Text, image and audio prompts differ only in the content blocks built by
:mod:`gemma_infer.messages`. Everything after that is identical, and lives here:

    apply_chat_template -> model.generate -> decode -> parse_response
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from ._logging import get_logger
from .config import Config, get_config
from .loader import ModelBundle, get_bundle
from .messages import Message

log = get_logger(__name__)

# Fallbacks, used only if processor.parse_response is unavailable or unrecognised.
# Gemma 4 spells its specials with pipes: <|turn>, <turn|>, <|think|>.
_THINK_PATTERN = re.compile(
    r"<(think|thought)>(.*?)</\1>|<\|think\|>(.*?)(?:<\|/?end_?of_?think\|>|<turn\|>|\Z)",
    re.DOTALL | re.IGNORECASE,
)
# Any <...> containing a pipe, plus the classic word-style specials. Requiring the
# pipe (and no nested angle brackets) keeps ordinary text like "a < b" intact.
_SPECIAL_TOKEN_PATTERN = re.compile(
    r"<[^<>]*\|[^<>]*>|</?(?:start_of_turn|end_of_turn|bos|eos|pad)>", re.IGNORECASE
)


@dataclass
class GenerationResult:
    """One model reply, with reasoning kept separate from the answer."""

    text: str
    thinking: str | None
    raw: str
    input_tokens: int
    output_tokens: int
    latency_s: float

    def __str__(self) -> str:
        return self.text


class GemmaEngine:
    """Owns the loaded model and is the only place ``generate`` is called."""

    def __init__(self, config: Config | None = None, bundle: ModelBundle | None = None):
        self.config = config or (bundle.config if bundle else get_config())
        self.bundle = bundle or get_bundle(self.config)

    # -- properties ------------------------------------------------------- #

    @property
    def processor(self) -> Any:
        return self.bundle.processor

    @property
    def model(self) -> Any:
        return self.bundle.model

    # -- public API ------------------------------------------------------- #

    def generate(
        self,
        messages: Sequence[Message],
        *,
        enable_thinking: bool | None = None,
        **gen_overrides: Any,
    ) -> GenerationResult:
        """Run one turn. ``gen_overrides`` win over ``generation:`` in the YAML."""
        import torch

        thinking = self.config.thinking.enabled if enable_thinking is None else enable_thinking
        inputs = self._encode(messages, thinking)
        input_len = int(inputs["input_ids"].shape[-1])
        kwargs = self.config.generation.as_kwargs(**gen_overrides)

        start = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **kwargs)
        latency = time.perf_counter() - start

        new_tokens = outputs[0][input_len:]
        raw = self.processor.decode(new_tokens, skip_special_tokens=False)
        text, reasoning = self._parse(raw, inputs)

        log.debug("generated %d tokens in %.2fs", len(new_tokens), latency)
        return GenerationResult(
            text=text,
            thinking=reasoning,
            raw=raw,
            input_tokens=input_len,
            output_tokens=int(len(new_tokens)),
            latency_s=latency,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        enable_thinking: bool | None = None,
        **gen_overrides: Any,
    ) -> Iterator[str]:
        """Yield decoded text chunks as they are produced.

        Chunks are raw — thinking output, when enabled, streams through inline.
        Use :meth:`generate` when you need reasoning separated from the answer.
        """
        from threading import Thread

        from transformers import TextIteratorStreamer

        thinking = self.config.thinking.enabled if enable_thinking is None else enable_thinking
        inputs = self._encode(messages, thinking)
        streamer = TextIteratorStreamer(
            getattr(self.processor, "tokenizer", self.processor),
            skip_prompt=True,
            skip_special_tokens=True,
        )
        kwargs = self.config.generation.as_kwargs(**gen_overrides)

        thread = Thread(
            target=self.model.generate, kwargs={**inputs, **kwargs, "streamer": streamer}
        )
        thread.start()
        try:
            yield from streamer
        finally:
            thread.join()

    # -- internals -------------------------------------------------------- #

    def _encode(self, messages: Sequence[Message], enable_thinking: bool) -> Any:
        """Tokenise a message list; identical for text, image and audio inputs."""
        inputs = self.processor.apply_chat_template(
            list(messages),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return inputs.to(self.model.device)

    def _parse(self, raw: str, inputs: Any) -> tuple[str, str | None]:
        """Split the raw decode into (answer, reasoning).

        Prefers ``processor.parse_response``; degrades to tag-stripping if a
        transformers change makes it absent or return an unfamiliar shape.
        """
        parser = getattr(self.processor, "parse_response", None)
        if parser is not None:
            try:
                text, reasoning = _normalise_parsed(parser(raw, prefix=inputs["input_ids"]))
                if text is not None:
                    return text.strip(), (reasoning.strip() if reasoning else None)
            except Exception as exc:  # pragma: no cover - version dependent
                log.debug("parse_response failed (%s); falling back to tag parsing", exc)
        return _strip_tags(raw)


def _normalise_parsed(parsed: Any) -> tuple[str | None, str | None]:
    """Coerce whatever ``parse_response`` returns into (text, thinking)."""
    if parsed is None:
        return None, None
    if isinstance(parsed, str):
        return parsed, None
    if isinstance(parsed, (list, tuple)):
        return _normalise_parsed(parsed[0]) if parsed else (None, None)

    def pick(keys: tuple[str, ...]) -> str | None:
        for key in keys:
            value = parsed.get(key) if isinstance(parsed, dict) else getattr(parsed, key, None)
            if isinstance(value, str) and value:
                return value
        return None

    text = pick(("content", "text", "response", "answer"))
    reasoning = pick(("thinking", "thought", "reasoning", "reasoning_content"))
    return text, reasoning


def _strip_tags(raw: str) -> tuple[str, str | None]:
    """Last-resort parse: pull out <think> blocks and drop special tokens."""
    reasoning_parts = [
        (match.group(2) or match.group(3) or "").strip()
        for match in _THINK_PATTERN.finditer(raw)
    ]
    reasoning_parts = [part for part in reasoning_parts if part]
    body = _THINK_PATTERN.sub("", raw)
    body = _SPECIAL_TOKEN_PATTERN.sub("", body).strip()
    return body, ("\n".join(reasoning_parts) or None)
