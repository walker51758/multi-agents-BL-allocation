from __future__ import annotations

import json

from src.llm.client import LLMClient
from src.models.schemas import AssetConfig, FeedbackPackage, InvestmentView


class AssetExpertAgent:
    def __init__(self, asset: AssetConfig, llm: LLMClient):
        self.asset = asset
        self.llm = llm

    def generate_initial_view(self, market_context: dict) -> InvestmentView:
        return self.llm.complete_json(
            system_prompt=self._system_prompt(),
            user_prompt=(
                "Generate the initial structured investment view.\n"
                f"Asset: {self.asset.id} ({self.asset.name})\n"
                f"Market context:\n{json.dumps(market_context, ensure_ascii=False, default=str)}"
            ),
            response_model=InvestmentView,
        )

    def revise_view(self, current_view: InvestmentView, feedback: FeedbackPackage) -> InvestmentView:
        feedback_payload = [issue.model_dump(mode="json") for issue in feedback.issues]
        return self.llm.complete_json(
            system_prompt=self._system_prompt(),
            user_prompt=(
                "Revise the current view in response to the review feedback. "
                "You must explicitly populate accepted_feedback, modifications, and rejected_feedback. "
                "If you reject any feedback, explain why the revised view is still logically consistent.\n\n"
                f"Current view:\n{current_view.model_dump_json(indent=2)}\n\n"
                f"Feedback:\n{json.dumps(feedback_payload, ensure_ascii=False, indent=2)}"
            ),
            response_model=InvestmentView,
        )

    def _system_prompt(self) -> str:
        return (
            "You are a specialist investment agent for one asset class. "
            "Return strict JSON only. Do not recommend portfolio weights. "
            "Produce a quantifiable, explainable, and calibratable investment view. "
            "The asset field must be the configured asset id. "
            f"Configured asset id: {self.asset.id}. "
            "expected_return must be annualized decimal return, not a percent string. "
            "confidence must be between 0 and 1."
        )
