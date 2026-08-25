# gemma-infer — multimodal inference for `google/gemma-4-E2B-it`

A small, readable Python project that runs Google's **Gemma 4 E2B-it** locally on
**text, images and audio**. One inference path, one YAML file for every tunable.

---

## What this model is

`google/gemma-4-E2B-it` is the instruction-tuned, on-device member of the Gemma 4
family. It takes **text, images and audio in, and produces text out**.

| | |
|---|---|
| Effective parameters | ~2.3B active (~5.1B counting embeddings) |
| Trick that makes that work | Per-Layer Embeddings (PLE) — embeddings stay off the hot path, so memory looks like a 2B model |
| Context | 128K tokens |
| Inputs | text · images (variable resolution, 70–1120 visual tokens) · audio (≤ 30s) |
| Output | text only |
| Reasoning | built-in thinking mode, toggled per call |
| Languages | 140+ |

The "E" in E2B means *effective* 2B — it is a bigger model that behaves like a 2B
one at inference time, which is why it fits on a laptop or phone.

## What you can do with it

- **Chat and instruction following** — general assistant work, with optional
  step-by-step reasoning you can read separately from the answer.
- **Image understanding** — captioning, visual Q&A, reading text out of
  screenshots/signs/documents, comparing several images in one turn.
- **Speech** — transcription (ASR) in the original language, and *direct*
  speech-to-translated-text: one model call, no ASR + MT pipeline.
- **Mixed prompts** — an image and an audio clip in the same turn, e.g. "does
  this recording describe this picture?"
- **Local and private** — small enough to run on a Mac; nothing leaves the machine
  after the weights are downloaded.

It is a small model: expect a capable generalist, not GPT-class reasoning. Video
input is supported by the model but deliberately not wired up here (see
[Extending](#extending)).

---

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The weights are **gated** on Hugging Face — accept the licence on the
[model page](https://huggingface.co/google/gemma-4-E2B-it), then:

```bash
huggingface-cli login
```

First run downloads roughly 10 GB into `~/.cache/huggingface`.

## Quickstart

```python
from gemma_infer import TextInference, ImageInference, AudioInference

# text
print(TextInference().ask("Explain per-layer embeddings in two sentences.").text)

# image — URL, local path, or a PIL.Image
print(ImageInference().caption("photo.jpg").text)

# audio — URL, local path, or a waveform array
print(AudioInference().transcribe("clip.wav").text)
```

Share one loaded model across modalities:

```python
from gemma_infer import GemmaEngine, ImageInference, AudioInference

engine = GemmaEngine()                      # weights load once
ImageInference(engine).ask("chart.png", "What is the trend?")
AudioInference(engine).translate("speech.wav", "French")
```

Every call returns a `GenerationResult`:

```python
r = TextInference().think("A bat and ball cost 1.10 ...")
r.text        # the answer
r.thinking    # the reasoning, kept out of .text (thinking mode only)
r.raw         # undecoded-ish output, before parsing
r.input_tokens, r.output_tokens, r.latency_s
```

## Examples

```bash
python examples/01_text_basic.py            # instruction, per-call overrides, chat session
python examples/02_text_thinking.py         # reasoning mode, thoughts split from answer
python examples/03_image_caption.py         # captioning, reading text in an image
python examples/04_image_vqa.py             # visual Q&A + multi-image comparison
python examples/05_audio_transcribe.py      # ASR, clip description, open questions
python examples/06_audio_translate.py       # speech -> another language directly
python examples/07_mixed_image_and_audio.py # image + audio in one turn, and streaming
```

They use public sample media, so nothing local is required.

## Configuration

All tunables live in `configs/` — no constants are hard-coded in `src/`.

**`configs/model.yaml`**

| Key | Meaning | Values |
|---|---|---|
| `model.id` / `model.revision` | which checkpoint | any Gemma 4 repo id |
| `model.dtype` | weight precision | `auto` (bf16 on GPU/MPS, fp32 on CPU), `bfloat16`, `float16`, `float32` |
| `model.device` | where to run | `auto` (mps > cuda > cpu), `mps`, `cuda`, `cpu` |
| `model.attn_implementation` | attention kernel | `eager`, `sdpa`, `flash_attention_2` (CUDA) |
| `model.cache_dir` / `local_files_only` | weight cache, offline mode | path / bool |
| `generation.max_new_tokens` | reply length cap | int ≥ 1 |
| `generation.temperature` / `top_p` / `top_k` | sampling | model card recommends `1.0` / `0.95` / `64` |
| `generation.do_sample` | sampling vs. greedy | bool (`false` drops the sampling knobs automatically) |
| `thinking.enabled` | reasoning mode by default | bool |
| `runtime.seed` | reproducibility | int |
| `runtime.log_level` | log verbosity | `DEBUG` … `ERROR` |
| `runtime.warn_on_cpu` | warn about slow CPU runs | bool |
| `runtime.mps_fallback` | sets `PYTORCH_ENABLE_MPS_FALLBACK=1` | bool |
| `modalities.image.visual_token_budget` | detail vs. speed per image | **70–1120** |
| `modalities.image.max_images_per_turn` | guard against oversized turns | int ≥ 1 |
| `modalities.audio.max_duration_s` | clip limit | ≤ **30** (model limit) |
| `modalities.audio.target_sample_rate` | resample rate when trimming | Hz |
| `modalities.audio.on_too_long` | policy for long clips | `warn`, `trim`, `error` |

**`configs/prompts.yaml`** holds every default prompt (transcription formatting
rules, caption/compare wording, the translation template with its
`{target_language}` placeholder). Change wording here, never in code.

Override without editing tracked files — later layers win:

```bash
# 1. configs/local.yaml (gitignored)   2. $GEMMA_CONFIG   3. load_config(overrides)
GEMMA_CONFIG=~/gemma-cuda.yaml python examples/01_text_basic.py
```

```python
from gemma_infer import GemmaEngine, load_config
engine = GemmaEngine(load_config({"generation": {"max_new_tokens": 2048}}))
```

Bad keys and out-of-range values fail at load time with a message naming the key,
rather than silently doing the wrong thing.

## Project layout

```
configs/
  model.yaml          every runtime constant
  prompts.yaml        every default prompt string
src/gemma_infer/
  config.py           YAML -> validated dataclasses; device/dtype resolution
  loader.py           processor + model construction, Mac/CUDA placement, caching
  messages.py         the ONLY module that knows the chat content schema
  engine.py           the ONLY module that calls model.generate
  modalities/
    base.py           shared engine plumbing
    text.py           ask / think / stream, ChatSession
    image.py          caption / ask / read_text / compare
    audio.py          transcribe / translate / describe / ask
examples/             one runnable script per capability
tests/                weight-free tests (config, messages, response parsing)
```

The design in one sentence: **all three modalities are the same call** —
`apply_chat_template → generate → decode → parse_response` — and differ only in
the content blocks `messages.py` builds. `messages.py` also enforces the model
card's ordering rule (**images → text → audio**) so no caller has to remember it.

## Running on a Mac

- `device: auto` picks **MPS** on Apple Silicon, and loads in bfloat16.
- `device_map="auto"` is deliberately **not** used on MPS (it is a CUDA sharding
  feature and misbehaves there); the model is placed with `.to("mps")` instead.
- `runtime.mps_fallback: true` sets `PYTORCH_ENABLE_MPS_FALLBACK=1` so ops MPS
  lacks silently run on CPU instead of crashing.
- Budget ~10 GB of RAM for weights plus activations; close other heavy apps.
- CPU fallback works but is very slow for a ~5B-parameter model — you get a
  warning when it happens.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ImportError: AutoModelForMultimodalLM` | `pip install -U 'transformers>=5.14.0'` — the Gemma 4 class only exists in transformers 5.x |
| `401` / `403` on download | accept the licence on the model page, then `huggingface-cli login` |
| MPS "op not implemented" crash | ensure `runtime.mps_fallback: true` (it must be set before torch loads) |
| Warning that audio is longer than 30s | trim the clip, or set `modalities.audio.on_too_long: trim` |
| Out of memory on image prompts | lower `modalities.image.visual_token_budget` toward 70 |
| Reply cut off mid-sentence | raise `generation.max_new_tokens` |
| Empty `result.thinking` | thinking mode was off — use `.think(...)` or set `thinking.enabled: true` |

## Tests

```bash
.venv/bin/python -m pytest -q     # no weights required
```

## Extending

- **Video**: the model accepts it (≤ 60s at 1 fps) via a
  `{"type": "video", "video": ...}` block. Add a `video_block` to `messages.py`
  and a `modalities/video.py` — nothing in `engine.py` needs to change.
- **A different Gemma 4 size**: change `model.id` (e.g. `google/gemma-4-E4B-it`).
  Note that audio input exists only on the E2B, E4B and 12B variants.
