"""Image tasks: captioning, visual Q&A, multi-image comparison, text reading."""

from __future__ import annotations

from typing import Any, Sequence

from ..engine import GenerationResult
from ..messages import MediaSource, build_messages
from .base import ModalityBase


class ImageInference(ModalityBase):
    """One or more images plus an instruction.

    Images are placed before the text automatically (see
    :func:`gemma_infer.messages.user_turn`), which is what the model card
    recommends. Detail level is governed by
    ``modalities.image.visual_token_budget`` in ``configs/model.yaml``.
    """

    def caption(self, image: MediaSource, **gen_overrides: Any) -> GenerationResult:
        """Describe a single image using ``prompts.image.caption``."""
        return self.ask(image, self.prompts.image.caption, **gen_overrides)

    def ask(
        self,
        image: MediaSource,
        question: str,
        *,
        system: str | None = None,
        **gen_overrides: Any,
    ) -> GenerationResult:
        """Visual question answering about one image."""
        return self._run([image], question, system, gen_overrides)

    def read_text(self, image: MediaSource, **gen_overrides: Any) -> GenerationResult:
        """Transcribe text visible in an image (signs, screenshots, documents)."""
        return self.ask(image, self.prompts.image.read_text, **gen_overrides)

    def compare(
        self,
        images: Sequence[MediaSource],
        question: str | None = None,
        *,
        system: str | None = None,
        **gen_overrides: Any,
    ) -> GenerationResult:
        """Reason across several images in one turn.

        Capped by ``modalities.image.max_images_per_turn``.
        """
        return self._run(
            list(images), question or self.prompts.image.compare, system, gen_overrides
        )

    def _run(
        self,
        images: Sequence[MediaSource],
        text: str,
        system: str | None,
        gen_overrides: dict[str, Any],
    ) -> GenerationResult:
        messages = build_messages(
            text=text,
            images=images,
            system=system if system is not None else self.prompts.image.system,
            config=self.config,
        )
        return self.engine.generate(messages, **gen_overrides)
