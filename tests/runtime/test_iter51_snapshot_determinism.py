from __future__ import annotations

import numpy as np
import pandas as pd

from fincore.runtime.data import AnalysisSnapshot


def test_analysis_snapshot_hashes_object_ndarrays_by_value_not_pointer() -> None:
    arr1 = np.array(["alpha_symbol_001", "beta_symbol_002"], dtype=object)
    arr2 = np.array(["".join(["alpha", "_symbol_001"]), "".join(["beta", "_symbol_002"])], dtype=object)
    assert arr1[0] == arr2[0] and arr1[0] is not arr2[0]

    snap1 = AnalysisSnapshot.from_inputs({"symbols": arr1, "str_series": pd.Series(["x", "y"])})
    snap2 = AnalysisSnapshot.from_inputs({"symbols": arr2, "str_series": pd.Series(["x", "y"])})
    assert snap1.digest == snap2.digest


def test_analysis_snapshot_deep_copies_nested_mutable_cells_and_unhashable_frames() -> None:
    nested_df = pd.DataFrame({"tags": [["tech", "us"], ["fin", "eu"]], "label": ["a", "b"]})
    nested_arr = np.array([{"k": 1}, {"k": 2}], dtype=object)

    snap = AnalysisSnapshot.from_inputs({"df": nested_df, "arr": nested_arr})
    nested_df["tags"].iloc[0].append("mutated")
    nested_arr[0]["k"] = 999

    mat = snap.materialize()
    assert mat["df"]["tags"].iloc[0] == ["tech", "us"]
    assert mat["arr"][0] == {"k": 1}

    mat["df"]["tags"].iloc[0].append("consumer_mutated")
    assert snap.materialize()["df"]["tags"].iloc[0] == ["tech", "us"]
