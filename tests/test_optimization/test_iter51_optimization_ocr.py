from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincore.optimization.exceptions import OptimizationError
from fincore.optimization.frontier import efficient_frontier
from fincore.optimization.objectives import optimize
from fincore.optimization.risk_parity import risk_parity


def test_optimize_rejects_infeasible_missing_sector_and_invalid_bounds() -> None:
    rets = pd.DataFrame(
        {"A": [0.01, 0.02, -0.01, 0.015], "B": [0.005, -0.005, 0.01, 0.002]},
        index=pd.date_range("2024-01-02", periods=4),
    )

    with pytest.raises(OptimizationError, match="no matching assets"):
        optimize(
            rets,
            objective="min_variance",
            sector_constraints={"MissingSector": (0.4, 0.8)},
            sector_map={"A": "Tech", "B": "Tech"},
        )

    with pytest.raises(ValueError, match="min <= max"):
        optimize(
            rets,
            objective="min_variance",
            sector_constraints={"Tech": (0.8, 0.4)},
            sector_map={"A": "Tech", "B": "Tech"},
        )

    with pytest.raises(OptimizationError, match="infeasible"):
        optimize(rets, objective="min_variance", max_weight=0.4)

    with pytest.raises(ValueError, match="non-negative and finite"):
        optimize(rets, objective="target_risk", target_volatility=-0.1)


def test_frontier_and_risk_parity_reject_bool_or_float_counts() -> None:
    rets = pd.DataFrame(
        {"A": [0.01, 0.02, -0.01, 0.015], "B": [0.005, -0.005, 0.01, 0.002]},
        index=pd.date_range("2024-01-02", periods=4),
    )
    with pytest.raises(ValueError, match="n_points"):
        efficient_frontier(rets, n_points=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_iter"):
        risk_parity(rets, max_iter=True)
