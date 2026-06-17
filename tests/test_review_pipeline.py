from __future__ import annotations

from src.agents.asset_expert import AssetExpertAgent
from src.agents.coordinator import ReviewCoordinator
from src.agents.review_agents import default_review_agents
from src.config import load_config
from src.models.schemas import Severity
from src.pipeline import run_agent_pipeline
from tests.fakes import AlwaysCriticalLLM, SequenceLLM


def test_feedback_iteration_revises_only_affected_assets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_config("configs/default.yaml", require_api_key=True)
    llm = SequenceLLM()
    experts = {asset.id: AssetExpertAgent(asset, llm) for asset in config.assets}
    coordinator = ReviewCoordinator(
        assets=config.assets,
        experts=experts,
        review_agents=default_review_agents(llm),
        max_iterations=3,
    )

    result = coordinator.run(config.raw["market_context"])

    assert result.status == "passed"
    assert len(result.review_rounds) == 2
    assert llm.revision_counts["equities"] == 1
    assert llm.revision_counts["bonds"] == 1
    assert llm.revision_counts["gold"] == 0
    assert any(
        issue.severity == Severity.warning
        for issue in result.review_rounds[-1].issues
    )


def test_pipeline_stops_after_persistent_critical(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_config("configs/default.yaml", require_api_key=True)

    result = run_agent_pipeline(config, AlwaysCriticalLLM())

    assert result.status == "failed"
    assert result.bl_inputs is None
    assert result.portfolio is None
    assert result.agent_result.unresolved_critical_issues


def test_warning_proceeds_to_bl_and_expands_omega(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_config("configs/default.yaml", require_api_key=True)

    result = run_agent_pipeline(config, SequenceLLM())

    assert result.status == "passed"
    assert result.bl_inputs is not None
    equities_idx = result.bl_inputs.assets.index("equities")
    bonds_idx = result.bl_inputs.assets.index("bonds")
    assert result.bl_inputs.omega[equities_idx][equities_idx] > result.bl_inputs.omega[bonds_idx][bonds_idx]
    assert result.portfolio is not None
    assert result.portfolio.success

