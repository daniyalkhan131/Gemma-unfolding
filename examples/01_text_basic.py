"""Text in, text out — the smallest possible run, plus a multi-turn chat.

Tune: generation.max_new_tokens / temperature in configs/model.yaml.
Run:  python examples/01_text_basic.py
"""

from _common import show

from gemma_infer import ChatSession, GemmaEngine, TextInference

engine = GemmaEngine()  # load the weights once and share them
text = TextInference(engine)

show("single instruction", text.ask("Write a short joke about saving RAM."))

# Per-call overrides beat the YAML defaults when you need an exception.
show(
    "deterministic + short",
    text.ask("Name three uses for an on-device VLM.", do_sample=False, max_new_tokens=120),
)

# A ChatSession keeps the history, so later turns can refer back.
chat = ChatSession(engine)
show("turn 1", chat.send("I'm benchmarking on an M-series Mac. Remember that."))
show("turn 2", chat.send("Given that, what dtype should I load in?"))
