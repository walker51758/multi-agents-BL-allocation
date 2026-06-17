from __future__ import annotations

import pytest

from src.config import MissingAPIKeyError, load_config


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        load_config("configs/default.yaml", require_api_key=True)


def test_llm_defaults_load_with_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    config = load_config("configs/default.yaml", require_api_key=True)

    assert config.llm.base_url == "https://api.deepseek.com"
    assert config.llm.model == "deepseek-v4-flash"
    assert config.llm.api_key == "test-key"

