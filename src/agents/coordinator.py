from __future__ import annotations

from collections import defaultdict

from src.agents.asset_expert import AssetExpertAgent
from src.agents.review_agents import BaseReviewAgent
from src.models.schemas import (
    AgentPipelineResult,
    AssetConfig,
    FeedbackPackage,
    InvestmentView,
    ReviewIssue,
    ReviewRound,
    Severity,
)


class ReviewCoordinator:
    def __init__(
        self,
        assets: list[AssetConfig],
        experts: dict[str, AssetExpertAgent],
        review_agents: list[BaseReviewAgent],
        max_iterations: int = 3,
    ):
        self.assets = assets
        self.experts = experts
        self.review_agents = review_agents
        self.max_iterations = max_iterations

    def run(self, market_context: dict) -> AgentPipelineResult:
        views_by_asset = {
            asset.id: self.experts[asset.id].generate_initial_view(market_context)
            for asset in self.assets
        }
        review_rounds: list[ReviewRound] = []
        unresolved_critical: list[ReviewIssue] = []

        for iteration in range(1, self.max_iterations + 1):
            views = [views_by_asset[asset.id] for asset in self.assets]
            issues = self._review_all(views, market_context)
            feedback_by_asset = self._build_feedback(issues)
            review_rounds.append(
                ReviewRound(
                    iteration=iteration,
                    issues=issues,
                    feedback_by_asset=feedback_by_asset,
                )
            )

            unresolved_critical = [
                issue for issue in issues if issue.severity == Severity.critical
            ]
            if not unresolved_critical:
                return AgentPipelineResult(
                    status="passed",
                    views=[views_by_asset[asset.id] for asset in self.assets],
                    review_rounds=review_rounds,
                )

            if iteration == self.max_iterations:
                break

            for asset_id, feedback in feedback_by_asset.items():
                if feedback.has_actionable_feedback:
                    views_by_asset[asset_id] = self.experts[asset_id].revise_view(
                        views_by_asset[asset_id],
                        feedback,
                    )

        return AgentPipelineResult(
            status="failed",
            views=[views_by_asset[asset.id] for asset in self.assets],
            review_rounds=review_rounds,
            unresolved_critical_issues=unresolved_critical,
        )

    def _review_all(self, views: list[InvestmentView], market_context: dict) -> list[ReviewIssue]:
        all_issues: list[ReviewIssue] = []
        for agent in self.review_agents:
            result = agent.review(views, market_context)
            for issue in result.issues:
                all_issues.append(
                    issue.model_copy(update={"review_agent": issue.review_agent or agent.name})
                )
        return _dedupe_issues(all_issues)

    def _build_feedback(self, issues: list[ReviewIssue]) -> dict[str, FeedbackPackage]:
        actionable = [
            issue for issue in issues if issue.severity in {Severity.critical, Severity.warning}
        ]
        by_asset: dict[str, list[ReviewIssue]] = defaultdict(list)
        for issue in actionable:
            for asset in issue.affected_assets:
                if asset in self.experts:
                    by_asset[asset].append(issue)
        return {
            asset: FeedbackPackage(asset=asset, issues=asset_issues)
            for asset, asset_issues in by_asset.items()
        }


def _dedupe_issues(issues: list[ReviewIssue]) -> list[ReviewIssue]:
    seen: set[tuple] = set()
    deduped: list[ReviewIssue] = []
    for issue in issues:
        key = (
            issue.review_agent,
            issue.severity,
            tuple(issue.affected_assets),
            issue.conflict_type.strip().lower(),
            issue.diagnosis.strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(issue)
    return deduped

