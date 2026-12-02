"""Shared settings for predicting expected ecological responses."""

from dataclasses import dataclass
import math


@dataclass(frozen=True, kw_only=True)
class EstimatorSettings:
    """Select one regressor for the spatial folds and the final reference fit."""

    family: str = "ridge"
    lasso_alpha: float = 0.001

    def __post_init__(self) -> None:
        if self.family not in ("ridge", "lasso", "random_forest", "xgboost"):
            raise ValueError("Model family must be ridge, lasso, random_forest, or xgboost.")
        if not math.isfinite(self.lasso_alpha) or self.lasso_alpha <= 0:
            raise ValueError("lasso_alpha must be positive and finite.")

    @property
    def uses_splines(self) -> bool:
        """Whether continuous predictors enter through additive cubic splines."""
        return self.family in ("ridge", "lasso")
