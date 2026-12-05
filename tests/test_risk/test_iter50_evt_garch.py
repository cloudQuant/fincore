from __future__ import annotations

import numpy as np
import pytest

from fincore.risk.evt import gev_fit, hill_estimator
from fincore.risk.garch import GARCH, GJRGARCH, conditional_es, conditional_var


def test_hill_estimator_and_gev_fit_validate_empty_tail_and_blocks() -> None:
    with pytest.raises(ValueError, match="No negative returns"):
        hill_estimator(np.array([0.01, 0.02, 0.03]), tail="lower")
    with pytest.raises(ValueError, match="No positive returns"):
        hill_estimator(np.array([-0.01, -0.02, -0.03]), tail="upper")
    with pytest.raises(ValueError, match="Not enough finite observations"):
        gev_fit(np.array([np.nan, np.inf, -np.inf]))
    with pytest.raises(ValueError, match="block_size must be a positive integer"):
        gev_fit(np.linspace(-0.05, 0.05, 20), block_size=0)
    with pytest.raises(ValueError, match="Not enough blocks"):
        gev_fit(np.linspace(-0.05, 0.05, 10), block_size=10)


def test_garch_family_validates_method_variance_and_tail_alpha() -> None:
    rng = np.random.default_rng(42)
    sample = rng.normal(0.0, 0.02, 60)

    with pytest.raises(ValueError, match="Unsupported GARCH estimation method"):
        GARCH().fit(sample, method="OLS")
    with pytest.raises(ValueError, match="positive variance"):
        GARCH().fit(np.zeros(30))
    with pytest.raises(ValueError, match="positive variance"):
        GJRGARCH().fit(np.zeros(30))
    with pytest.raises(ValueError, match="alpha must be finite"):
        conditional_var(sample, alpha=0.0)
    with pytest.raises(ValueError, match="alpha must be finite"):
        conditional_es(sample, alpha=1.2)
