from __future__ import annotations

import numpy as np

from src.agents.aggregator import BLAggregatorAgent
from src.agents.asset_expert import AssetExpertAgent
from src.agents.coordinator import ReviewCoordinator
from src.agents.review_agents import default_review_agents
from src.bl.black_litterman import black_litterman_posterior, covariance_from_config
from src.config import AppConfig
from src.llm.client import LLMClient
from src.models.schemas import PipelineResult, Severity
from src.optimization.optimizer import optimize_portfolio


def run_agent_pipeline(config: AppConfig, llm: LLMClient) -> PipelineResult:
    experts = {
        asset.id: AssetExpertAgent(asset=asset, llm=llm)
        for asset in config.assets
    }
    coordinator = ReviewCoordinator(
        assets=config.assets,
        experts=experts,
        review_agents=default_review_agents(llm),
        max_iterations=config.raw["review"]["max_iterations"],
    )
    agent_result = coordinator.run(config.raw.get("market_context", {}))
    if agent_result.status == "failed":
        return PipelineResult(status="failed", agent_result=agent_result)

    assets = config.asset_ids
    covariance = covariance_from_config(config.raw, assets)
    market_weights = np.asarray([asset.market_weight for asset in config.assets], dtype=float)
    latest_issues = agent_result.review_rounds[-1].issues if agent_result.review_rounds else []
    aggregator = BLAggregatorAgent(
        assets=assets,
        warning_confidence_haircut=config.raw["review"]["warning_confidence_haircut"],
        minimum_confidence=config.raw["review"]["minimum_confidence"],
    )
    bl_inputs = aggregator.build_inputs(
        agent_result.views,
        [issue for issue in latest_issues if issue.severity == Severity.warning],
    )
    posterior = black_litterman_posterior(
        assets=assets,
        covariance=covariance,
        market_weights=market_weights,
        bl_inputs=bl_inputs,
        tau=config.raw["black_litterman"]["tau"],
        risk_aversion=config.raw["black_litterman"]["risk_aversion"],
    )

    previous_weights = _previous_weights(config.raw.get("current_weights"), assets)
    portfolio = optimize_portfolio(
        assets=assets,
        expected_returns=np.asarray(posterior.posterior_returns, dtype=float),
        covariance=covariance,
        max_weights=np.asarray([asset.max_weight for asset in config.assets], dtype=float),
        risk_aversion=config.raw["optimization"]["risk_aversion"],
        previous_weights=previous_weights,
        turnover_limit=config.raw["optimization"].get("turnover_limit"),
    )

    return PipelineResult(
        status="passed",
        agent_result=agent_result,
        bl_inputs=bl_inputs,
        posterior=posterior,
        portfolio=portfolio,
        metadata={"latest_warning_count": len(bl_inputs.adjusted_confidences)},
    )


def _previous_weights(raw_weights: dict | None, assets: list[str]) -> np.ndarray | None:
    if not raw_weights:
        return None
    return np.asarray([raw_weights.get(asset, 0.0) for asset in assets], dtype=float)

