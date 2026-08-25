"""Multimodal inference for google/gemma-4-E2B-it.

Quick start::

    from gemma_infer import TextInference

    text = TextInference()
    print(text.ask("Explain per-layer embeddings in two sentences.").text)

Every modality shares one loaded model — pass the same engine around::

    from gemma_infer import GemmaEngine, ImageInference, AudioInference

    engine = GemmaEngine()
    ImageInference(engine).caption("photo.jpg")
    AudioInference(engine).transcribe("clip.wav")
"""

from .config import Config, ConfigError, get_config, load_config
from .engine import GemmaEngine, GenerationResult
from .loader import ModelBundle, get_bundle, load_bundle
from .messages import MediaError, build_messages, user_turn
from .modalities import AudioInference, ChatSession, ImageInference, TextInference

__version__ = "0.1.0"

__all__ = [
    "AudioInference",
    "ChatSession",
    "Config",
    "ConfigError",
    "GemmaEngine",
    "GenerationResult",
    "ImageInference",
    "MediaError",
    "ModelBundle",
    "TextInference",
    "build_messages",
    "get_bundle",
    "get_config",
    "load_bundle",
    "load_config",
    "user_turn",
]
