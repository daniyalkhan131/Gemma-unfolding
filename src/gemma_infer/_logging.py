"""Tiny logging helper so every module logs the same way."""

from __future__ import annotations

import logging

_ROOT_NAME = "gemma_infer"
_configured = False


def configure(level: str = "INFO") -> None:
    """Attach a single stream handler to the package logger (idempotent)."""
    global _configured
    logger = logging.getLogger(_ROOT_NAME)
    logger.setLevel(level.upper())
    if not _configured:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
        _configured = True


def get_logger(name: str) -> logging.Logger:
    """Logger for a submodule, e.g. ``get_logger(__name__)``."""
    suffix = name.rsplit(".", 1)[-1]
    return logging.getLogger(f"{_ROOT_NAME}.{suffix}")
