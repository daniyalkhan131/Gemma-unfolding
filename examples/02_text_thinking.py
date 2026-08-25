"""Reasoning mode: the model thinks first, and we get the thoughts separately.

The reasoning lands in result.thinking, never mixed into result.text.
Tune: thinking.enabled in configs/model.yaml to make this the default everywhere.
Run:  python examples/02_text_thinking.py
"""

from _common import show

from gemma_infer import TextInference

text = TextInference()

puzzle = (
    "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. "
    "How much does the ball cost?"
)

show("thinking off", text.ask(puzzle))
show("thinking on", text.think(puzzle, max_new_tokens=1024))
