from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.models.schemas import AssetConfig


class LLMSettings(BaseModel):
    api_key: str
    base_url: str
    model: str
    json_repair_attempts: int = Field(default=2, ge=0)


class AppConfig(BaseModel):
    raw: dict[str, Any]
    assets: list[AssetConfig]
    llm: LLMSettings

    @property
    def asset_ids(self) -> list[str]:
        return [asset.id for asset in self.assets]


class MissingAPIKeyError(RuntimeError):
    pass


def load_config(path: str | Path, require_api_key: bool = True) -> AppConfig:
    load_dotenv()
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    llm_raw = raw.get("llm", {})
    api_key_env = llm_raw.get("api_key_env", "OPENAI_API_KEY")
    base_url_env = llm_raw.get("base_url_env", "OPENAI_BASE_URL")
    model_env = llm_raw.get("model_env", "OPENAI_MODEL")

    api_key = os.getenv(api_key_env, "")
    if require_api_key and not api_key:
        raise MissingAPIKeyError(
            f"Missing {api_key_env}. Set it in the environment or a local .env file before running the pipeline."
        )

    llm = LLMSettings(
        api_key=api_key,
        base_url=os.getenv(base_url_env, llm_raw.get("default_base_url", "https://api.deepseek.com")),
        model=os.getenv(model_env, llm_raw.get("default_model", "deepseek-v4-flash")),
        json_repair_attempts=llm_raw.get("json_repair_attempts", 2),
    )
    assets = [AssetConfig.model_validate(asset) for asset in raw["assets"]]
    return AppConfig(raw=raw, assets=assets, llm=llm)

