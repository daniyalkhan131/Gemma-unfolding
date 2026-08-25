"""Speech straight into another language — one model call, no ASR + MT pipeline.

Tune: prompts.audio.translate (it takes a {target_language} placeholder).
Run:  python examples/06_audio_translate.py
"""

from _common import SAMPLE_AUDIO, show

from gemma_infer import AudioInference

audio = AudioInference()

for language in ("French", "Hindi"):
    show(f"speech -> {language}", audio.translate(SAMPLE_AUDIO, language))
