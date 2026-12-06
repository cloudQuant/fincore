from __future__ import annotations

import numpy as np
import pytest

from fincore.simulation.base import compute_statistics, estimate_parameters, validate_returns
from fincore.simulation.monte_carlo import MonteCarlo
from fincore.simulation.paths import geometric_brownian_motion, latin_hypercube_sampling
from fincore.simulation.scenarios import stress_test


def test_simulation_rejects_infinities_and_handles_single_sample_without_warning() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_returns(np.array([0.01, np.inf]))

    drift, vol = estimate_parameters(np.array([0.01, np.inf]))
    assert np.isclose(drift, 0.01 * 252)
    assert vol == 0.0

    stats = compute_statistics(np.array([[1.0, 1.05]]))
    assert stats["std"] == 0.0


def test_gbm_monte_carlo_and_stress_test_validate_parameters() -> None:
    with pytest.raises(ValueError, match="sigma"):
        geometric_brownian_motion(100.0, 0.05, -0.2, 1.0, 1 / 252, 10)
    with pytest.raises(ValueError, match="dt"):
        geometric_brownian_motion(100.0, 0.05, 0.2, 1.0, 0.0, 10)
    with pytest.raises(ValueError, match="n_paths"):
        geometric_brownian_motion(100.0, 0.05, 0.2, 1.0, 1 / 252, 0)
    with pytest.raises(ValueError, match="n_samples"):
        latin_hypercube_sampling(0, 3)

    mc = MonteCarlo(np.array([0.01, -0.01, 0.02]))
    with pytest.raises(ValueError, match="horizon"):
        mc.simulate(n_paths=10, horizon=0)

    with pytest.raises(ValueError, match="Unknown scenario"):
        stress_test(np.array([0.01, -0.01, np.inf]), scenarios=["nonexistent"])
