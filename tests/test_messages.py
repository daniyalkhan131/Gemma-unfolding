"""Message-building tests — no model weights, no torch needed."""

from __future__ import annotations

import pytest

from gemma_infer.config import load_config
from gemma_infer.messages import MediaError, build_messages, user_turn

URL_IMAGE = "https://example.com/a.png"
URL_AUDIO = "https://example.com/a.wav"


def types_of(message):
    return [block["type"] for block in message["content"]]


def test_blocks_are_ordered_images_text_audio():
    turn = user_turn(text="hi", images=[URL_IMAGE], audio=[URL_AUDIO])
    assert types_of(turn) == ["image", "text", "audio"]


def test_url_and_object_sources_use_the_right_keys():
    turn = user_turn(images=[URL_IMAGE], audio=[URL_AUDIO], text="hi")
    image, _, audio = turn["content"]
    assert image == {"type": "image", "url": URL_IMAGE}
    assert audio == {"type": "audio", "audio": URL_AUDIO}

    sentinel = object()  # e.g. a PIL.Image
    assert user_turn(images=[sentinel])["content"][0] == {"type": "image", "image": sentinel}


def test_missing_local_file_fails_clearly():
    with pytest.raises(MediaError, match="file not found"):
        user_turn(images=["/nope/missing.png"])


def test_empty_turn_is_rejected():
    with pytest.raises(MediaError, match="at least one"):
        user_turn()


def test_image_count_is_capped_by_config():
    cfg = load_config({"modalities": {"image": {"max_images_per_turn": 2}}})
    with pytest.raises(MediaError, match="max_images_per_turn"):
        user_turn(text="compare", images=[URL_IMAGE] * 3, config=cfg)


def test_build_messages_layers_system_history_and_turn():
    history = [{"role": "user", "content": [{"type": "text", "text": "earlier"}]}]
    messages = build_messages(text="now", system="be brief", history=history)
    assert [m["role"] for m in messages] == ["system", "user", "user"]
    assert messages[0]["content"] == "be brief"
    assert messages[-1]["content"][0]["text"] == "now"
