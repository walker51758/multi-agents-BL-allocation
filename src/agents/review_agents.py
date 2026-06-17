from __future__ import annotations

import json
from abc import ABC, abstractmethod

from src.llm.client import LLMClient
from src.models.schemas import InvestmentView, ReviewResult


class BaseReviewAgent(ABC):
    name: str

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def review(self, views: list[InvestmentView], market_context: dict) -> ReviewResult:
        payload = [view.model_dump(mode="json") for view in views]
        return self.llm.complete_json(
            system_prompt=self._system_prompt(),
            user_prompt=(
                f"Review the following investment views as {self.name}. "
                "Return a ReviewResult JSON object. If there are no issues, return an empty issues array.\n\n"
                f"Market context:\n{json.dumps(market_context, ensure_ascii=False, indent=2, default=str)}\n\n"
                f"Views:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
            ),
            response_model=ReviewResult,
        )

    def _system_prompt(self) -> str:
        return (
            "You are a second-layer review agent in a multi-agent investment workflow. "
            "You do not produce portfolio weights. "
            "You identify conflicts that should be sent back to asset experts for revision. "
            "Use severity=critical only when the conflict blocks a coherent Black-Litterman view set. "
            "Use severity=warning when the view can proceed but confidence or uncertainty should be adjusted. "
            "Return strict JSON only. "
            f"Your review_agent name must be {self.name}. "
            f"{self.review_focus()}"
        )

    @abstractmethod
    def review_focus(self) -> str:
        ...


class MacroConsistencyReviewAgent(BaseReviewAgent):
    name = "MacroConsistencyReviewAgent"

    def review_focus(self) -> str:
        return (
            "Check whether macro assumptions are mutually consistent across growth, inflation, rates, "
            "USD direction, liquidity, and risk appetite. Flag combinations such as simultaneous high-growth, "
            "deep recession, falling rates, and strong risk aversion when the asset views do not reconcile them."
        )


class CrossAssetLogicReviewAgent(BaseReviewAgent):
    name = "CrossAssetLogicReviewAgent"

    def review_focus(self) -> str:
        return (
            "Check cross-asset financial logic: equities versus bonds, gold versus USD, commodities versus "
            "inflation, REITs versus rates, and bitcoin versus liquidity. Flag contradictions that lack a "
            "clear shared explanation."
        )


class CorrelationRiskReviewAgent(BaseReviewAgent):
    name = "CorrelationRiskReviewAgent"

    def review_focus(self) -> str:
        return (
            "Check whether several views depend on the same hidden risk factor, such as risk appetite, "
            "liquidity, duration, USD weakness, or inflation. Flag cases where signals are not independent "
            "and confidence should be reduced or Omega expanded."
        )


class StressScenarioReviewAgent(BaseReviewAgent):
    name = "StressScenarioReviewAgent"

    def review_focus(self) -> str:
        return (
            "Stress the views under inflation rebound with rate increases, recession shock, rapid USD strength, "
            "liquidity contraction, and geopolitical risk escalation. Identify views that fail together or need "
            "explicit risk qualification."
        )


def default_review_agents(llm: LLMClient) -> list[BaseReviewAgent]:
    return [
        MacroConsistencyReviewAgent(llm),
        CrossAssetLogicReviewAgent(llm),
        CorrelationRiskReviewAgent(llm),
        StressScenarioReviewAgent(llm),
    ]
