"""Model + processor construction.

Kept separate from :mod:`gemma_infer.engine` because loading is where all the
platform-specific awkwardness lives (Apple Silicon in particular).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from ._logging import configure as configure_logging
from ._logging import get_logger
from .config import Config, get_config, resolve_device, resolve_dtype

log = get_logger(__name__)

_UPGRADE_HINT = (
    "AutoModelForMultimodalLM is missing from your transformers install — it is the "
    "Gemma 4 entry point and only exists in transformers 5.x.\n"
    "Fix: pip install -U 'transformers>=5.14.0'"
)


@dataclass
class ModelBundle:
    """A loaded processor + model, plus the resolved runtime facts."""

    processor: Any
    model: Any
    device: str
    dtype: str
    config: Config


def _import_classes() -> tuple[Any, Any]:
    """Import the Gemma 4 classes with an actionable error if unavailable."""
    try:
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except ImportError as exc:  # pragma: no cover - depends on installed version
        raise ImportError(_UPGRADE_HINT) from exc
    return AutoProcessor, AutoModelForMultimodalLM


# How Gemma4Processor spells "visual token budget": soft-token count on the image
# processor, and the matching placeholder length on the processor itself.
_VISUAL_BUDGET_ATTRS = ("max_soft_tokens", "image_seq_length")


def _apply_visual_token_budget(processor: Any, budget: int) -> None:
    """Wire ``modalities.image.visual_token_budget`` into the processor.

    Only attributes that already exist are touched, so a future processor
    rename degrades to "budget ignored" instead of crashing the load.
    """
    applied = []
    for target in (getattr(processor, "image_processor", None), processor):
        for attr in _VISUAL_BUDGET_ATTRS:
            if target is not None and hasattr(target, attr):
                setattr(target, attr, budget)
                applied.append(f"{type(target).__name__}.{attr}")
    if applied:
        log.debug("visual token budget %d applied to %s", budget, ", ".join(applied))
    else:
        log.warning(
            "processor exposes no visual token budget attribute; the configured "
            "value (%d) is being ignored",
            budget,
        )


def load_bundle(config: Config | None = None) -> ModelBundle:
    """Load processor + model according to ``config`` (uncached)."""
    config = config or get_config()
    runtime = config.runtime
    configure_logging(runtime.log_level)

    if runtime.mps_fallback:
        # Must be set before torch initialises its MPS backend.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    import torch
    from transformers import set_seed

    AutoProcessor, AutoModelForMultimodalLM = _import_classes()

    device = resolve_device(config.model.device)
    dtype_name = resolve_dtype(config.model.dtype, device)
    torch_dtype = getattr(torch, dtype_name)
    set_seed(runtime.seed)

    if device == "cpu" and runtime.warn_on_cpu:
        log.warning(
            "running on CPU — this model is ~5B parameters with embeddings, expect "
            "very slow generation. Set model.device in configs/model.yaml to override."
        )
    log.info("loading %s (device=%s, dtype=%s)", config.model.id, device, dtype_name)

    common = {
        "revision": config.model.revision,
        "cache_dir": config.model.cache_dir,
        "local_files_only": config.model.local_files_only,
    }

    processor = AutoProcessor.from_pretrained(config.model.id, **common)
    _apply_visual_token_budget(processor, config.image.visual_token_budget)

    load_kwargs: dict[str, Any] = {
        **common,
        "dtype": torch_dtype,
        "attn_implementation": config.model.attn_implementation,
    }
    if device == "cuda":
        # Only CUDA benefits from accelerate's sharding; on MPS it causes
        # offload-hook trouble, so we place the model manually instead.
        load_kwargs["device_map"] = "auto"

    model = AutoModelForMultimodalLM.from_pretrained(config.model.id, **load_kwargs)
    if device != "cuda":
        model = model.to(device)
    model.eval()

    log.info("model ready on %s", device)
    return ModelBundle(
        processor=processor, model=model, device=device, dtype=dtype_name, config=config
    )


@lru_cache(maxsize=2)
def _cached_bundle(key: tuple[str, str, str, str], config: Config) -> ModelBundle:
    return load_bundle(config)


def get_bundle(config: Config | None = None) -> ModelBundle:
    """Cached :func:`load_bundle` — repeated calls reuse the weights in memory."""
    config = config or get_config()
    key = (
        config.model.id,
        config.model.revision,
        config.model.device,
        config.model.dtype,
    )
    return _cached_bundle(key, config)
