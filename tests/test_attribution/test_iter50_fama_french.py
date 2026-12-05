from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincore.attribution.fama_french import FamaFrenchModel, calculate_idiosyncratic_risk


def test_fama_french_fit_subtracts_risk_free_rate_and_decomposes_cleanly() -> None:
    rng = np.random.default_rng(11)
    n = 80
    factors = pd.DataFrame(
        {
            "MKT": rng.normal(0.0005, 0.01, n),
            "SMB": rng.normal(0.0, 0.005, n),
            "HML": rng.normal(0.0, 0.005, n),
        }
    )
    rf = 0.0002
    true_alpha = 0.0004
    returns = pd.Series(rf + true_alpha + 1.2 * factors["MKT"] - 0.3 * factors["SMB"] + 0.5 * factors["HML"])

    model = FamaFrenchModel(model_type="3factor", risk_free_rate=rf)
    fit = model.fit(returns, factors)
    assert np.isclose(fit["alpha"], true_alpha, atol=1e-12)

    decomp = model.attribution_decomposition(returns, factors)
    assert np.isclose(decomp["unexplained"], 0.0, atol=1e-12)

    with pytest.raises(ValueError, match="non-negative"):
        model.fit(returns, factors, method="wls", weights=np.full(n, -1.0))
    with pytest.raises(ValueError, match="positive sum"):
        model.fit(returns, factors, method="wls", weights=np.zeros(n))


def test_calculate_idiosyncratic_risk_fits_each_asset_independently() -> None:
    rng = np.random.default_rng(19)
    n = 120
    mkt = rng.normal(0.0, 0.015, n)
    factors = pd.DataFrame(
        {
            "MKT": mkt,
            "SMB": rng.normal(0.0, 0.005, n),
            "HML": rng.normal(0.0, 0.005, n),
            "RMW": rng.normal(0.0, 0.004, n),
            "CMA": rng.normal(0.0, 0.004, n),
        }
    )
    # Asset A is pure market (zero idiosyncratic noise); Asset B has zero market beta and pure idiosyncratic noise
    idio_b = rng.normal(0.0, 0.02, n)
    returns = pd.DataFrame({"A": 1.5 * mkt, "B": idio_b})

    vols = calculate_idiosyncratic_risk(returns, factors)
    assert vols["A"] < 1e-10
    assert np.isclose(vols["B"], np.std(idio_b), rtol=0.05)
