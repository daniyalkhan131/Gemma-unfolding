"""Shared plumbing for the modality wrappers.

Every wrapper is a thin task layer: it picks a prompt from ``configs/prompts.yaml``,
builds a message list, and hands it to the shared :class:`~gemma_infer.engine.GemmaEngine`.
No prompt strings or numeric constants belong in these classes.
"""

from __future__ import annotations

from ..config import Config, Prompts, get_config
from ..engine import GemmaEngine


class ModalityBase:
    """Holds a (possibly shared) engine so weights load only once per process."""

    def __init__(self, engine: GemmaEngine | None = None, config: Config | None = None):
        self.config: Config = config or (engine.config if engine else get_config())
        self.engine: GemmaEngine = engine or GemmaEngine(self.config)

    @property
    def prompts(self) -> Prompts:
        return self.config.prompts
