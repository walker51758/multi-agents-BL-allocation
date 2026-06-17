from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.models.schemas import PortfolioResult


def optimize_portfolio(
    assets: list[str],
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    max_weights: np.ndarray,
    risk_aversion: float,
    previous_weights: np.ndarray | None = None,
    turnover_limit: float | None = None,
) -> PortfolioResult:
    n_assets = len(assets)
    bounds = [(0.0, float(max_weight)) for max_weight in max_weights]
    initial = _initial_guess(max_weights)

    constraints = [{"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}]
    if previous_weights is not None and turnover_limit is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda weights: turnover_limit - np.sum(np.abs(weights - previous_weights)),
            }
        )

    result = minimize(
        fun=lambda weights: _negative_utility(
            weights,
            expected_returns,
            covariance,
            risk_aversion,
        ),
        x0=initial,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10},
    )

    weights = result.x if result.success else initial
    expected_return = float(expected_returns @ weights)
    variance = float(weights.T @ covariance @ weights)
    turnover = (
        float(np.sum(np.abs(weights - previous_weights)))
        if previous_weights is not None
        else None
    )

    return PortfolioResult(
        assets=assets,
        weights={asset: float(weight) for asset, weight in zip(assets, weights)},
        expected_return=expected_return,
        volatility=float(np.sqrt(max(variance, 0.0))),
        objective_value=-float(result.fun) if result.success else float("nan"),
        turnover=turnover,
        success=bool(result.success),
        message=str(result.message),
    )


def _negative_utility(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    risk_aversion: float,
) -> float:
    utility = expected_returns @ weights - 0.5 * risk_aversion * weights.T @ covariance @ weights
    return -float(utility)


def _initial_guess(max_weights: np.ndarray) -> np.ndarray:
    n_assets = len(max_weights)
    weights = np.ones(n_assets) / n_assets
    weights = np.minimum(weights, max_weights)
    residual = 1.0 - weights.sum()
    if residual > 0:
        capacity = max_weights - weights
        capacity_sum = capacity.sum()
        if capacity_sum <= 0:
            raise ValueError("Weight caps are infeasible; total max weight is below 1.")
        weights += residual * capacity / capacity_sum
    return weights

