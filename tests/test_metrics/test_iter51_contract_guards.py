from __future__ import annotations

import numpy as np
import pytest

from fincore.data.contracts import RequestPolicy
from fincore.exceptions import ValidationError, ensure_not_nan, safe_divide, safe_sqrt
from fincore.metrics._rolling import rolling_window
from fincore.portfolio.capacity import CapacityConfig


def test_request_policy_and_capacity_config_reject_nan_inf_and_bool() -> None:
    for bad_timeout in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeouts must be positive"):
            RequestPolicy(connect_timeout=bad_timeout)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_attempts"):
        RequestPolicy(max_attempts=True)

    for bad_cap in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="capital_base must be positive"):
            CapacityConfig(capital_base=bad_cap)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mean_volume_window"):
        CapacityConfig(mean_volume_window=True)
    with pytest.raises(ValueError, match="last_n_days"):
        CapacityConfig(last_n_days=True)


def test_exception_helpers_and_rolling_window_handle_numpy_floats_and_reject_bool() -> None:
    with pytest.raises(ValidationError, match="cannot be NaN"):
        ensure_not_nan(np.float32("nan"), "alpha")
    assert ensure_not_nan(np.float32("nan"), "alpha", replace_with=0.0) == 0.0

    with pytest.raises(TypeError, match="boolean"):
        safe_divide(1.0, False)
    with pytest.raises(TypeError, match="boolean"):
        safe_sqrt(True)
    with pytest.raises(ValueError, match="positive integer"):
        rolling_window(np.array([1.0, 2.0, 3.0]), True)
