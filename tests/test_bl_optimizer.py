from __future__ import annotations

import numpy as np

from src.agents.aggregator import BLAggregatorAgent
from src.bl.black_litterman import black_litterman_posterior
from src.models.schemas import InvestmentView, ReviewIssue, Severity
from src.optimization.optimizer import optimize_portfolio


def test_bl_inputs_dimensions_and_warning_haircut():
    assets = ["equities", "bonds"]
    views = [
        _view("equities", 0.08, 0.7),
        _view("bonds", 0.03, 0.6),
    ]
    issue = ReviewIssue(
        issue_id="w1",
        review_agent="CorrelationRiskReviewAgent",
        severity=Severity.warning,
        affected_assets=["equities"],
        conflict_type="shared_factor",
        diagnosis="Shared risk factor.",
        required_revision="Lower confidence.",
    )

    result = BLAggregatorAgent(assets).build_inputs(views, [issue])

    assert len(result.p) == 2
    assert len(result.p[0]) == 2
    assert len(result.q) == 2
    assert len(result.omega) == 2
    assert result.adjusted_confidences["equities"] < 0.7


def test_posterior_and_optimizer_constraints():
    assets = ["equities", "bonds"]
    covariance = np.array([[0.04, -0.003], [-0.003, 0.01]])
    market_weights = np.array([0.6, 0.4])
    bl_inputs = BLAggregatorAgent(assets).build_inputs(
        [_view("equities", 0.08, 0.7), _view("bonds", 0.03, 0.6)],
        [],
    )

    posterior = black_litterman_posterior(
        assets,
        covariance,
        market_weights,
        bl_inputs,
        tau=0.05,
        risk_aversion=2.5,
    )
    assert not np.isnan(posterior.posterior_returns).any()

    portfolio = optimize_portfolio(
        assets=assets,
        expected_returns=np.asarray(posterior.posterior_returns),
        covariance=covariance,
        max_weights=np.array([0.7, 0.8]),
        risk_aversion=3.0,
        previous_weights=np.array([0.6, 0.4]),
        turnover_limit=0.4,
    )

    weights = np.asarray(list(portfolio.weights.values()))
    assert portfolio.success
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= -1e-8)
    assert weights[0] <= 0.7 + 1e-8
    assert portfolio.turnover <= 0.4 + 1e-8


def _view(asset: str, expected_return: float, confidence: float) -> InvestmentView:
    return InvestmentView(
        asset=asset,
        direction="bullish",
        expected_return=expected_return,
        horizon_months=12,
        confidence=confidence,
        rationale=["r"],
        macro_assumptions=["m"],
        valuation_view="v",
        flow_view="f",
        key_risks=["k"],
        sensitivity_factors=["s"],
    )

