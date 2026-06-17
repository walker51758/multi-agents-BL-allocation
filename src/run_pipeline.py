from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import MissingAPIKeyError, load_config
from src.llm.client import OpenAICompatibleClient
from src.pipeline import run_agent_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the multi-agent Black-Litterman allocation pipeline."
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path.",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, require_api_key=True)
    except MissingAPIKeyError as exc:
        print(f"Configuration error: {exc}")
        return 2

    result = run_agent_pipeline(config, OpenAICompatibleClient(config.llm))
    output = result.model_dump(mode="json")
    formatted = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(formatted, encoding="utf-8")
    else:
        print(formatted)

    return 0 if result.status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

