"""Tests for OpenAI-compatible backend support (strata / vLLM / Ollama OpenAI mode)."""
import json
from unittest.mock import patch, MagicMock

import pytest


def test_openai_client_builds_messages_and_parses_content():
    from agent_reasoning.client import OpenAIClient

    captured = {}

    def fake_post(url, json=None, **kwargs):
        captured['url'] = url
        captured['payload'] = json
        resp = MagicMock()
        resp.__enter__ = lambda self: self
        resp.__exit__ = lambda *a: None
        resp.raise_for_status = lambda: None
        resp.json = lambda: {"choices": [{"message": {"content": "HELLO"}}]}
        resp.iter_lines = lambda: []
        return resp

    with patch("agent_reasoning.client._SESSION.post", side_effect=fake_post):
        client = OpenAIClient(model="qwen4", base_url="http://host:8091/v1")
        out = list(client.generate("Hi", system="Be brief", stream=False))

    assert out == ["HELLO"]
    assert captured["url"] == "http://host:8091/v1/chat/completions"
    assert captured["payload"]["messages"][0] == {"role": "system", "content": "Be brief"}
    assert captured["payload"]["messages"][1] == {"role": "user", "content": "Hi"}


def test_create_client_selects_openai_backend():
    from agent_reasoning.client import create_client, OpenAIClient

    with patch("agent_reasoning.config.load_config", return_value={
        "backend": "openai",
        "openai": {"base_url": "http://host:8091/v1", "api_key": "x", "model": "qwen4"},
    }):
        c = create_client()
    assert isinstance(c, OpenAIClient)
    assert c.model == "qwen4"
