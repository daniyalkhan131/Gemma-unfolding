"""Text-only tasks: instructions, multi-turn chat, explicit reasoning."""

from __future__ import annotations

from typing import Any, Iterator, Sequence

from ..config import Config
from ..engine import GemmaEngine, GenerationResult
from ..messages import Message, assistant_turn, build_messages, user_turn
from .base import ModalityBase


class TextInference(ModalityBase):
    """Prompts with no media attached."""

    def ask(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: Sequence[Message] = (),
        **gen_overrides: Any,
    ) -> GenerationResult:
        """Single instruction. ``system`` defaults to ``prompts.text.system``."""
        messages = build_messages(
            text=prompt,
            system=system if system is not None else self.prompts.text.system,
            history=history,
            config=self.config,
        )
        return self.engine.generate(messages, **gen_overrides)

    def think(self, prompt: str, *, system: str | None = None, **gen_overrides: Any) -> GenerationResult:
        """Same as :meth:`ask` but forces the model's reasoning mode on.

        The reasoning lands in ``result.thinking``, the answer in ``result.text``.
        """
        return self.ask(prompt, system=system, enable_thinking=True, **gen_overrides)

    def stream(self, prompt: str, *, system: str | None = None, **gen_overrides: Any) -> Iterator[str]:
        """Token-by-token output for the same single-instruction prompt."""
        messages = build_messages(
            text=prompt,
            system=system if system is not None else self.prompts.text.system,
            config=self.config,
        )
        return self.engine.stream(messages, **gen_overrides)


class ChatSession:
    """Multi-turn conversation that remembers previous turns."""

    def __init__(
        self,
        engine: GemmaEngine | None = None,
        config: Config | None = None,
        system: str | None = None,
    ):
        self.text = TextInference(engine=engine, config=config)
        self.system = system if system is not None else self.text.prompts.text.system
        self.history: list[Message] = []

    def send(self, prompt: str, **gen_overrides: Any) -> GenerationResult:
        result = self.text.ask(
            prompt, system=self.system, history=list(self.history), **gen_overrides
        )
        # Record the exchange so the next turn sees it.
        self.history.append(user_turn(text=prompt, config=self.text.config))
        self.history.append(assistant_turn(result.text))
        return result

    def reset(self) -> None:
        self.history.clear()
