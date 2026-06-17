from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Direction(str, Enum):
    bullish = "bullish"
    neutral = "neutral"
    bearish = "bearish"


class Severity(str, Enum):
    critical = "critical"
    warning = "warning"
    info = "info"


class AssetConfig(BaseModel):
    id: str
    name: str
    max_weight: float = Field(gt=0, le=1)
    market_weight: float = Field(ge=0, le=1)


class InvestmentView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset: str
    direction: Direction
    expected_return: float = Field(
        description="Annualized expected return in decimal form, for example 0.08 for 8%."
    )
    horizon_months: int = Field(gt=0, le=120)
    confidence: float = Field(ge=0, le=1)
    rationale: list[str] = Field(min_length=1)
    macro_assumptions: list[str] = Field(min_length=1)
    valuation_view: str
    flow_view: str
    key_risks: list[str] = Field(min_length=1)
    sensitivity_factors: list[str] = Field(min_length=1)
    accepted_feedback: list[str] = Field(default_factory=list)
    modifications: list[str] = Field(default_factory=list)
    rejected_feedback: list[str] = Field(default_factory=list)


class ReviewIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_id: str
    review_agent: str
    severity: Severity
    affected_assets: list[str] = Field(min_length=1)
    conflict_type: str
    diagnosis: str
    required_revision: str
    suggested_confidence_adjustment: float = Field(default=0.0, ge=-1.0, le=1.0)
    scenario_if_applicable: str | None = None

    @field_validator("affected_assets")
    @classmethod
    def normalize_assets(cls, assets: list[str]) -> list[str]:
        return sorted(set(assets))


class ReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_agent: str
    issues: list[ReviewIssue] = Field(default_factory=list)
    summary: str


class FeedbackPackage(BaseModel):
    asset: str
    issues: list[ReviewIssue]

    @property
    def has_actionable_feedback(self) -> bool:
        return bool(self.issues)


class ReviewRound(BaseModel):
    iteration: int
    issues: list[ReviewIssue]
    feedback_by_asset: dict[str, FeedbackPackage]


class AgentPipelineResult(BaseModel):
    status: Literal["passed", "failed"]
    views: list[InvestmentView]
    review_rounds: list[ReviewRound]
    unresolved_critical_issues: list[ReviewIssue] = Field(default_factory=list)


class BLInputs(BaseModel):
    assets: list[str]
    p: list[list[float]]
    q: list[float]
    omega: list[list[float]]
    adjusted_confidences: dict[str, float]


class PosteriorEstimate(BaseModel):
    assets: list[str]
    prior_returns: list[float]
    posterior_returns: list[float]


class PortfolioResult(BaseModel):
    assets: list[str]
    weights: dict[str, float]
    expected_return: float
    volatility: float
    objective_value: float
    turnover: float | None = None
    success: bool
    message: str


class PipelineResult(BaseModel):
    status: Literal["passed", "failed"]
    agent_result: AgentPipelineResult
    bl_inputs: BLInputs | None = None
    posterior: PosteriorEstimate | None = None
    portfolio: PortfolioResult | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

