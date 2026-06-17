from __future__ import annotations

import numpy as np

from src.models.schemas import BLInputs, InvestmentView, ReviewIssue, Severity


class BLAggregatorAgent:
    """Deterministically converts reviewed views into BL matrices."""

    def __init__(
        self,
        assets: list[str],
        warning_confidence_haircut: float = 0.15,
        minimum_confidence: float = 0.05,
    ):
        self.assets = assets
        self.warning_confidence_haircut = warning_confidence_haircut
        self.minimum_confidence = minimum_confidence

    def build_inputs(self, views: list[InvestmentView], issues: list[ReviewIssue]) -> BLInputs:
        view_by_asset = {view.asset: view for view in views}
        warning_counts = self._warning_counts(issues)

        p_rows: list[list[float]] = []
        q: list[float] = []
        omega_diag: list[float] = []
        adjusted_confidences: dict[str, float] = {}

        for asset in self.assets:
            view = view_by_asset[asset]
            p_row = [0.0] * len(self.assets)
            p_row[self.assets.index(asset)] = 1.0
            confidence = self._adjust_confidence(view.confidence, warning_counts.get(asset, 0))
            horizon_adjustment = max(view.horizon_months, 1) / 12.0
            variance = (1.0 - confidence + self.minimum_confidence) * horizon_adjustment

            p_rows.append(p_row)
            q.append(view.expected_return)
            omega_diag.append(variance)
            adjusted_confidences[asset] = confidence

        omega = np.diag(omega_diag).tolist()
        return BLInputs(
            assets=self.assets,
            p=p_rows,
            q=q,
            omega=omega,
            adjusted_confidences=adjusted_confidences,
        )

    def _adjust_confidence(self, confidence: float, warning_count: int) -> float:
        adjusted = confidence - self.warning_confidence_haircut * warning_count
        return max(self.minimum_confidence, min(1.0, adjusted))

    def _warning_counts(self, issues: list[ReviewIssue]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for issue in issues:
            if issue.severity != Severity.warning:
                continue
            for asset in issue.affected_assets:
                counts[asset] = counts.get(asset, 0) + 1
        return counts

