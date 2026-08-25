"""Audio tasks: transcription (ASR), speech translation, open questions."""

from __future__ import annotations

from typing import Any

from ..engine import GenerationResult
from ..messages import MediaSource, build_messages
from .base import ModalityBase


class AudioInference(ModalityBase):
    """A clip plus an instruction.

    Audio is placed after the text automatically, per the model card. Clips
    longer than ``modalities.audio.max_duration_s`` (30s, a hard model limit)
    are handled according to ``modalities.audio.on_too_long``.
    """

    def transcribe(self, audio: MediaSource, **gen_overrides: Any) -> GenerationResult:
        """Speech to text in the original language (``prompts.audio.transcribe``)."""
        return self._run(audio, self.prompts.audio.transcribe, None, gen_overrides)

    def translate(
        self, audio: MediaSource, target_language: str, **gen_overrides: Any
    ) -> GenerationResult:
        """Speech straight to text in ``target_language`` — no separate ASR step."""
        prompt = self.prompts.audio.translate.format(target_language=target_language)
        return self._run(audio, prompt, None, gen_overrides)

    def describe(self, audio: MediaSource, **gen_overrides: Any) -> GenerationResult:
        """Describe the clip: speakers, tone, background sounds."""
        return self._run(audio, self.prompts.audio.describe, None, gen_overrides)

    def ask(
        self,
        audio: MediaSource,
        question: str,
        *,
        system: str | None = None,
        **gen_overrides: Any,
    ) -> GenerationResult:
        """Any other question about the clip."""
        return self._run(audio, question, system, gen_overrides)

    def _run(
        self,
        audio: MediaSource,
        text: str,
        system: str | None,
        gen_overrides: dict[str, Any],
    ) -> GenerationResult:
        messages = build_messages(
            text=text,
            audio=[audio],
            system=system if system is not None else self.prompts.audio.system,
            config=self.config,
        )
        return self.engine.generate(messages, **gen_overrides)
