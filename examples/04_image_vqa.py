"""Visual question answering, and reasoning across several images at once.

Tune: modalities.image.max_images_per_turn caps how many images one turn may carry.
Run:  python examples/04_image_vqa.py
"""

from _common import SAMPLE_IMAGE, show

from gemma_infer import ImageInference

image = ImageInference()

show("vqa", image.ask(SAMPLE_IMAGE, "What time of day is it, and how can you tell?"))

show(
    "multi-image",
    image.compare(
        [SAMPLE_IMAGE, SAMPLE_IMAGE],
        "These are two views. List anything that differs between them.",
    ),
)
