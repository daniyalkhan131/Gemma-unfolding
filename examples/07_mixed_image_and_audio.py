"""One turn carrying an image AND an audio clip.

build_messages orders the blocks as images -> text -> audio, which is what the
model card recommends; you never have to remember it at the call site.

This example also shows sharing a single loaded model between modalities, and
streaming output token by token.

Run: python examples/07_mixed_image_and_audio.py
"""

from _common import SAMPLE_AUDIO, SAMPLE_IMAGE, show

from gemma_infer import GemmaEngine, TextInference, build_messages

# Load the weights once, reuse everywhere.
engine = GemmaEngine()

messages = build_messages(
    text="Does the spoken audio describe the scene in this image? Answer yes or no, then explain.",
    images=[SAMPLE_IMAGE],
    audio=[SAMPLE_AUDIO],
    system="You are a careful multimodal analyst.",
)
show("image + audio in one turn", engine.generate(messages))

print("\n=== streaming ===")
for chunk in TextInference(engine).stream("Describe the Golden Gate Bridge in 3 sentences."):
    print(chunk, end="", flush=True)
print()
