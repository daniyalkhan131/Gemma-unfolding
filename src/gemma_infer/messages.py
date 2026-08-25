"""Chat message construction — the only module that knows the content schema.

Gemma 4 takes one uniform message list regardless of modality::

    [{"role": "user", "content": [
        {"type": "image", "url": "..."},      # images first
        {"type": "text",  "text": "..."},     # then the instruction
        {"type": "audio", "audio": "..."},    # audio last
    ]}]

That ordering is the model card's recommendation, and :func:`user_turn` enforces
it so no caller has to remember it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from ._logging import get_logger
from .config import AudioCfg, Config, ImageCfg, get_config

log = get_logger(__name__)

Message = dict[str, Any]
ContentBlock = dict[str, Any]
#: A URL, a local path, or an already-loaded object (PIL.Image / numpy array).
MediaSource = Any


class MediaError(ValueError):
    """Raised when a media input cannot be used as given."""


# --------------------------------------------------------------------------- #
# Content blocks
# --------------------------------------------------------------------------- #


def _is_url(source: Any) -> bool:
    return isinstance(source, str) and source.startswith(("http://", "https://"))


def _resolve_path(source: str | Path) -> str:
    path = Path(source).expanduser()
    if not path.exists():
        raise MediaError(f"file not found: {path}")
    return str(path.resolve())


def text_block(text: str) -> ContentBlock:
    if not isinstance(text, str) or not text.strip():
        raise MediaError("text block requires a non-empty string")
    return {"type": "text", "text": text}


def image_block(source: MediaSource) -> ContentBlock:
    """Image content block from a URL, a local path, or a ``PIL.Image``."""
    if _is_url(source):
        return {"type": "image", "url": source}
    if isinstance(source, (str, Path)):
        return {"type": "image", "url": _resolve_path(source)}
    return {"type": "image", "image": source}  # PIL.Image / ndarray passthrough


def audio_block(source: MediaSource) -> ContentBlock:
    """Audio content block from a URL, a local path, or a waveform array."""
    if _is_url(source) or not isinstance(source, (str, Path)):
        return {"type": "audio", "audio": source}
    return {"type": "audio", "audio": _resolve_path(source)}


# --------------------------------------------------------------------------- #
# Guards (limits come from configs/model.yaml)
# --------------------------------------------------------------------------- #


def _check_images(images: Sequence[MediaSource], cfg: ImageCfg) -> None:
    if len(images) > cfg.max_images_per_turn:
        raise MediaError(
            f"{len(images)} images in one turn exceeds "
            f"modalities.image.max_images_per_turn={cfg.max_images_per_turn}"
        )


def _audio_duration(source: MediaSource) -> float | None:
    """Duration in seconds, or None when it cannot be probed cheaply."""
    if not isinstance(source, (str, Path)) or _is_url(source):
        return None  # don't download a remote file just to measure it
    try:
        import librosa

        return float(librosa.get_duration(path=str(source)))
    except Exception as exc:  # pragma: no cover - depends on local codecs
        log.debug("could not probe audio duration for %s: %s", source, exc)
        return None


def _prepare_audio(source: MediaSource, cfg: AudioCfg) -> MediaSource:
    """Apply the ``on_too_long`` policy; may return a trimmed waveform array."""
    duration = _audio_duration(source)
    if duration is None or duration <= cfg.max_duration_s:
        return source

    message = (
        f"audio is {duration:.1f}s, longer than the {cfg.max_duration_s}s the model "
        f"accepts; only the first {cfg.max_duration_s}s are meaningful"
    )
    if cfg.on_too_long == "error":
        raise MediaError(message)
    if cfg.on_too_long == "trim":
        import librosa

        log.warning("%s — trimming", message)
        waveform, _ = librosa.load(
            str(source), sr=cfg.target_sample_rate, duration=cfg.max_duration_s
        )
        return waveform
    log.warning("%s — passing through unchanged", message)
    return source


# --------------------------------------------------------------------------- #
# Turns
# --------------------------------------------------------------------------- #


def system_turn(text: str) -> Message:
    return {"role": "system", "content": text}


def assistant_turn(text: str) -> Message:
    return {"role": "assistant", "content": [text_block(text)]}


def user_turn(
    text: str | None = None,
    images: Iterable[MediaSource] = (),
    audio: Iterable[MediaSource] = (),
    config: Config | None = None,
) -> Message:
    """Build one user turn, ordering blocks as images -> text -> audio."""
    config = config or get_config()
    images = list(images)
    audio = list(audio)

    if not text and not images and not audio:
        raise MediaError("a user turn needs at least one of text, images or audio")

    _check_images(images, config.image)

    content: list[ContentBlock] = [image_block(src) for src in images]
    if text:
        content.append(text_block(text))
    content.extend(audio_block(_prepare_audio(src, config.audio)) for src in audio)
    return {"role": "user", "content": content}


def build_messages(
    text: str | None = None,
    images: Iterable[MediaSource] = (),
    audio: Iterable[MediaSource] = (),
    system: str | None = None,
    history: Sequence[Message] = (),
    config: Config | None = None,
) -> list[Message]:
    """Full message list: optional system prompt, prior turns, then this turn."""
    messages: list[Message] = []
    if system:
        messages.append(system_turn(system))
    messages.extend(history)
    messages.append(user_turn(text=text, images=images, audio=audio, config=config))
    return messages
