"""Image in, description out.

Any of these works as the source: an https URL, a local path, or a PIL.Image.
Tune: modalities.image.visual_token_budget (70-1120) for detail vs. speed,
      prompts.image.caption for the wording.
Run:  python examples/03_image_caption.py
"""

from _common import SAMPLE_IMAGE, show

from gemma_infer import ImageInference

image = ImageInference()

show("caption", image.caption(SAMPLE_IMAGE))
show("read any visible text", image.read_text(SAMPLE_IMAGE))

# Local files work identically:
# show("local", image.caption("~/Pictures/receipt.jpg"))
