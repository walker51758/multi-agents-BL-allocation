from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel

from src.models.schemas import InvestmentView, ReviewIssue, ReviewResult, Severity


class SequenceLLM:
    def __init__(self):
        self.initial_counts = defaultdict(int)
        self.revision_counts = defaultdict(int)
        self.review_counts = defaultdict(int)

    def complete_json(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]):
        if response_model is InvestmentView:
            asset = _asset_from_prompt(user_prompt)
            is_revision = "Revise the current view" in user_prompt
            if is_revision:
                self.revision_counts[asset] += 1
            else:
                self.initial_counts[asset] += 1
            return _view(asset, revised=is_revision)

        if response_model is ReviewResult:
            agent = _agent_from_system(system_prompt)
            self.review_counts[agent] += 1
            if self.review_counts[agent] == 1 and agent == "MacroConsistencyReviewAgent":
                return ReviewResult(
                    review_agent=agent,
                    summary="Initial macro conflict.",
                    issues=[
                        ReviewIssue(
                            issue_id="macro-1",
                            review_agent=agent,
                            severity=Severity.critical,
                            affected_assets=["equities", "bonds"],
                            conflict_type="macro_assumption_conflict",
                            diagnosis="Equities and bonds rely on incompatible growth assumptions.",
                            required_revision="Reconcile growth and rate assumptions.",
                            suggested_confidence_adjustment=-0.2,
                        )
                    ],
                )
            if agent == "CorrelationRiskReviewAgent":
                return ReviewResult(
                    review_agent=agent,
                    summary="Residual shared risk factor.",
                    issues=[
                        ReviewIssue(
                            issue_id="corr-1",
                            review_agent=agent,
                            severity=Severity.warning,
                            affected_assets=["equities"],
                            conflict_type="shared_risk_factor",
                            diagnosis="Equities still rely on risk appetite recovery.",
                            required_revision="Proceed with lower effective confidence.",
                            suggested_confidence_adjustment=-0.15,
                        )
                    ],
                )
            return ReviewResult(review_agent=agent, summary="No blocking issues.", issues=[])

        raise AssertionError(f"Unexpected response model: {response_model}")


class AlwaysCriticalLLM(SequenceLLM):
    def complete_json(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]):
        if response_model is ReviewResult:
            agent = _agent_from_system(system_prompt)
            if agent == "MacroConsistencyReviewAgent":
                return ReviewResult(
                    review_agent=agent,
                    summary="Persistent conflict.",
                    issues=[
                        ReviewIssue(
                            issue_id=f"macro-{self.review_counts[agent]}",
                            review_agent=agent,
                            severity=Severity.critical,
                            affected_assets=["equities"],
                            conflict_type="persistent_conflict",
                            diagnosis="The conflict persists.",
                            required_revision="Revise again.",
                        )
                    ],
                )
            return ReviewResult(review_agent=agent, summary="No issue.", issues=[])
        return super().complete_json(system_prompt, user_prompt, response_model)


def _asset_from_prompt(prompt: str) -> str:
    for asset in ["equities", "bonds", "commodities", "gold", "reits", "usd", "bitcoin"]:
        if f"Asset: {asset}" in prompt or f'"asset":"{asset}"' in prompt or f'"asset": "{asset}"' in prompt:
            return asset
    raise AssertionError(f"Could not infer asset from prompt: {prompt[:200]}")


def _agent_from_system(prompt: str) -> str:
    for agent in [
        "MacroConsistencyReviewAgent",
        "CrossAssetLogicReviewAgent",
        "CorrelationRiskReviewAgent",
        "StressScenarioReviewAgent",
    ]:
        if agent in prompt:
            return agent
    raise AssertionError(f"Could not infer review agent from prompt: {prompt[:200]}")


def _view(asset: str, revised: bool) -> InvestmentView:
    return InvestmentView(
        asset=asset,
        direction="bullish" if asset not in {"usd", "bonds"} else "neutral",
        expected_return={
            "equities": 0.08,
            "bonds": 0.03,
            "commodities": 0.05,
            "gold": 0.04,
            "reits": 0.06,
            "usd": 0.02,
            "bitcoin": 0.12,
        }[asset],
        horizon_months=12,
        confidence=0.70 if not revised else 0.60,
        rationale=["Structured test view."],
        macro_assumptions=["Moderate growth and stable liquidity."],
        valuation_view="Neutral valuation.",
        flow_view="Flows are balanced.",
        key_risks=["Policy shock."],
        sensitivity_factors=["Rates", "USD", "liquidity"],
        accepted_feedback=["accepted"] if revised else [],
        modifications=["revised assumptions"] if revised else [],
        rejected_feedback=[],
    )

