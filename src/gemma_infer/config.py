"""Typed configuration loaded from YAML.

Load order (each layer deep-merged over the previous):

1. ``configs/model.yaml`` + ``configs/prompts.yaml`` (the latter under key ``prompts``)
2. ``configs/local.yaml``            — optional, gitignored
3. ``$GEMMA_CONFIG``                 — optional, path to another YAML file
4. ``overrides=`` passed to :func:`load_config`

No module outside this file holds a tunable constant.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, get_type_hints

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"

MODEL_CONFIG_PATH = CONFIG_DIR / "model.yaml"
PROMPTS_CONFIG_PATH = CONFIG_DIR / "prompts.yaml"
LOCAL_CONFIG_PATH = CONFIG_DIR / "local.yaml"

VALID_DEVICES = ("auto", "mps", "cuda", "cpu")
VALID_DTYPES = ("auto", "bfloat16", "float16", "float32")
VALID_TOO_LONG = ("warn", "trim", "error")

# Model-imposed limits, kept here so validation has a single source of truth.
VISUAL_TOKEN_BUDGET_RANGE = (70, 1120)
MAX_AUDIO_SECONDS = 30


class ConfigError(ValueError):
    """Raised when the YAML does not describe a usable configuration."""


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelCfg:
    id: str
    revision: str
    dtype: str
    device: str
    attn_implementation: str
    cache_dir: str | None
    local_files_only: bool

    def __post_init__(self) -> None:
        if self.device not in VALID_DEVICES:
            raise ConfigError(f"model.device must be one of {VALID_DEVICES}, got {self.device!r}")
        if self.dtype not in VALID_DTYPES:
            raise ConfigError(f"model.dtype must be one of {VALID_DTYPES}, got {self.dtype!r}")


@dataclass(frozen=True)
class GenerationCfg:
    max_new_tokens: int
    do_sample: bool
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ConfigError("generation.max_new_tokens must be >= 1")
        if not 0.0 <= self.top_p <= 1.0:
            raise ConfigError("generation.top_p must be in [0, 1]")
        if self.temperature < 0:
            raise ConfigError("generation.temperature must be >= 0")

    def as_kwargs(self, **overrides: Any) -> dict[str, Any]:
        """Generation kwargs for ``model.generate``, with per-call overrides applied."""
        kwargs = {f.name: getattr(self, f.name) for f in fields(self)}
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        if not kwargs.get("do_sample"):
            # Greedy decoding ignores these and transformers warns loudly about it.
            for key in ("temperature", "top_p", "top_k"):
                kwargs.pop(key, None)
        return kwargs


@dataclass(frozen=True)
class ThinkingCfg:
    enabled: bool


@dataclass(frozen=True)
class RuntimeCfg:
    seed: int
    log_level: str
    warn_on_cpu: bool
    mps_fallback: bool


@dataclass(frozen=True)
class ImageCfg:
    visual_token_budget: int
    max_images_per_turn: int

    def __post_init__(self) -> None:
        low, high = VISUAL_TOKEN_BUDGET_RANGE
        if not low <= self.visual_token_budget <= high:
            raise ConfigError(
                f"modalities.image.visual_token_budget must be in [{low}, {high}], "
                f"got {self.visual_token_budget}"
            )
        if self.max_images_per_turn < 1:
            raise ConfigError("modalities.image.max_images_per_turn must be >= 1")


@dataclass(frozen=True)
class AudioCfg:
    max_duration_s: float
    target_sample_rate: int
    on_too_long: str

    def __post_init__(self) -> None:
        if not 0 < self.max_duration_s <= MAX_AUDIO_SECONDS:
            raise ConfigError(
                f"modalities.audio.max_duration_s must be in (0, {MAX_AUDIO_SECONDS}] "
                f"(model limit), got {self.max_duration_s}"
            )
        if self.on_too_long not in VALID_TOO_LONG:
            raise ConfigError(
                f"modalities.audio.on_too_long must be one of {VALID_TOO_LONG}, "
                f"got {self.on_too_long!r}"
            )


@dataclass(frozen=True)
class ModalitiesCfg:
    image: ImageCfg
    audio: AudioCfg


@dataclass(frozen=True)
class TextPrompts:
    system: str


@dataclass(frozen=True)
class ImagePrompts:
    system: str
    caption: str
    compare: str
    read_text: str


@dataclass(frozen=True)
class AudioPrompts:
    system: str
    transcribe: str
    translate: str
    describe: str


@dataclass(frozen=True)
class Prompts:
    text: TextPrompts
    image: ImagePrompts
    audio: AudioPrompts


@dataclass(frozen=True)
class Config:
    model: ModelCfg
    generation: GenerationCfg
    thinking: ThinkingCfg
    runtime: RuntimeCfg
    modalities: ModalitiesCfg
    prompts: Prompts

    @property
    def image(self) -> ImageCfg:
        return self.modalities.image

    @property
    def audio(self) -> AudioCfg:
        return self.modalities.audio


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    return data


def _deep_merge(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _build(cls: type, data: Any, path: str) -> Any:
    """Instantiate a (possibly nested) dataclass, failing loudly on bad keys."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path} must be a mapping, got {type(data).__name__}")

    expected = [f.name for f in fields(cls)]
    unknown = set(data) - set(expected)
    if unknown:
        raise ConfigError(f"unknown key(s) under {path}: {sorted(unknown)}")
    missing = set(expected) - set(data)
    if missing:
        raise ConfigError(f"missing key(s) under {path}: {sorted(missing)}")

    # ``from __future__ import annotations`` makes field.type a string, so resolve.
    hints = get_type_hints(cls)

    kwargs: dict[str, Any] = {}
    for name in expected:
        annotation = hints[name]
        value = data[name]
        if isinstance(annotation, type) and is_dataclass(annotation):
            kwargs[name] = _build(annotation, value, f"{path}.{name}")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _raw_config(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    data = _read_yaml(MODEL_CONFIG_PATH)
    data = _deep_merge(data, {"prompts": _read_yaml(PROMPTS_CONFIG_PATH)})

    if LOCAL_CONFIG_PATH.exists():
        data = _deep_merge(data, _read_yaml(LOCAL_CONFIG_PATH))

    env_path = os.environ.get("GEMMA_CONFIG")
    if env_path:
        data = _deep_merge(data, _read_yaml(Path(env_path).expanduser()))

    if overrides:
        data = _deep_merge(data, overrides)
    return data


def load_config(overrides: Mapping[str, Any] | None = None) -> Config:
    """Build a validated :class:`Config`. ``overrides`` is a nested dict merged last."""
    raw = _raw_config(overrides)
    return _build(Config, raw, "config")


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Process-wide default config (cached). Use :func:`load_config` for variants."""
    return load_config()


# --------------------------------------------------------------------------- #
# Device / dtype resolution
# --------------------------------------------------------------------------- #


def resolve_device(requested: str = "auto") -> str:
    """Turn ``model.device`` into a concrete device string: mps > cuda > cpu."""
    if requested != "auto":
        return requested

    import torch  # imported lazily so config stays usable without a torch install

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_dtype(requested: str, device: str) -> str:
    """Turn ``model.dtype`` into a concrete torch dtype name.

    bfloat16 on accelerators; float32 on CPU, where float16 is both slow and
    numerically fragile.
    """
    if requested != "auto":
        return requested
    return "float32" if device == "cpu" else "bfloat16"
