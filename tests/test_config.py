"""Config tests — no model weights, no torch needed."""

from __future__ import annotations

import pytest

from gemma_infer.config import (
    Config,
    ConfigError,
    load_config,
    resolve_dtype,
)


def test_defaults_load_and_validate():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.model.id == "google/gemma-4-E2B-it"
    # prompts.yaml is merged in under `prompts`
    assert cfg.prompts.audio.transcribe.strip()
    assert "{target_language}" in cfg.prompts.audio.translate


def test_overrides_are_deep_merged():
    cfg = load_config({"generation": {"max_new_tokens": 7}})
    assert cfg.generation.max_new_tokens == 7
    # sibling keys survive the merge
    assert cfg.generation.top_k == 64


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        load_config({"generation": {"nonexistent": 1}})


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"modalities": {"image": {"visual_token_budget": 5000}}}, "visual_token_budget"),
        ({"modalities": {"audio": {"max_duration_s": 120}}}, "max_duration_s"),
        ({"modalities": {"audio": {"on_too_long": "explode"}}}, "on_too_long"),
        ({"model": {"device": "tpu"}}, "model.device"),
        ({"generation": {"max_new_tokens": 0}}, "max_new_tokens"),
    ],
)
def test_out_of_range_values_are_rejected(overrides, match):
    with pytest.raises(ConfigError, match=match):
        load_config(overrides)


def test_generation_kwargs_apply_overrides():
    cfg = load_config()
    kwargs = cfg.generation.as_kwargs(max_new_tokens=32)
    assert kwargs["max_new_tokens"] == 32
    assert kwargs["temperature"] == 1.0

    # Greedy decoding drops the sampling knobs so transformers doesn't warn.
    greedy = cfg.generation.as_kwargs(do_sample=False)
    assert "temperature" not in greedy and "top_p" not in greedy


def test_dtype_resolution():
    assert resolve_dtype("auto", "cpu") == "float32"
    assert resolve_dtype("auto", "mps") == "bfloat16"
    assert resolve_dtype("float16", "cpu") == "float16"  # explicit always wins
