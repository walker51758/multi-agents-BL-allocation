from __future__ import annotations

import numpy as np

from src.models.schemas import BLInputs, PosteriorEstimate


def market_implied_returns(
    covariance: np.ndarray,
    market_weights: np.ndarray,
    risk_aversion: float,
) -> np.ndarray:
    return risk_aversion * covariance @ market_weights


def black_litterman_posterior(
    assets: list[str],
    covariance: np.ndarray,
    market_weights: np.ndarray,
    bl_inputs: BLInputs,
    tau: float,
    risk_aversion: float,
) -> PosteriorEstimate:
    pi = market_implied_returns(covariance, market_weights, risk_aversion)
    p = np.asarray(bl_inputs.p, dtype=float)
    q = np.asarray(bl_inputs.q, dtype=float)
    omega = np.asarray(bl_inputs.omega, dtype=float)

    tau_sigma = tau * covariance
    middle = np.linalg.inv(p @ tau_sigma @ p.T + omega)
    posterior = pi + tau_sigma @ p.T @ middle @ (q - p @ pi)

    return PosteriorEstimate(
        assets=assets,
        prior_returns=pi.tolist(),
        posterior_returns=posterior.tolist(),
    )


def covariance_from_config(config: dict, assets: list[str]) -> np.ndarray:
    rows = [config["covariance"][asset] for asset in assets]
    matrix = np.asarray(rows, dtype=float)
    if matrix.shape != (len(assets), len(assets)):
        raise ValueError("Covariance matrix shape does not match assets.")
    return matrix


def vector_from_asset_field(asset_configs: list, field: str) -> np.ndarray:
    return np.asarray([getattr(asset, field) for asset in asset_configs], dtype=float)

