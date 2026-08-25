"""Speech to text, no separate ASR model involved.

Clips must be <= 30s (a model limit). Longer clips follow
modalities.audio.on_too_long: warn | trim | error.
Tune: prompts.audio.transcribe controls the output formatting rules.
Run:  python examples/05_audio_transcribe.py
"""

from _common import SAMPLE_AUDIO, show

from gemma_infer import AudioInference

audio = AudioInference()

show("transcription", audio.transcribe(SAMPLE_AUDIO))
show("what's in the clip", audio.describe(SAMPLE_AUDIO))
show("open question", audio.ask(SAMPLE_AUDIO, "Summarise this in one sentence."))
