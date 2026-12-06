"""Immutable, copy-on-ingest input snapshots for runtime execution."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd


def _has_python_objects(dtype: Any) -> bool:
    return bool(getattr(dtype, "hasobject", False))


def _copy_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if _has_python_objects(value.dtype):
            copied_arr = np.empty(value.shape, dtype=object)
            copied_arr.flat[:] = [_copy_value(item) for item in value.flat]
            return copied_arr
        return value.copy()
    if isinstance(value, pd.Series):
        copied_s = value.copy(deep=True)
        if _has_python_objects(copied_s.dtype):
            return pd.Series(
                [_copy_value(item) for item in copied_s.tolist()],
                index=_copy_value(copied_s.index),
                name=_copy_value(copied_s.name),
                dtype=copied_s.dtype,
            )
        return copied_s
    if isinstance(value, pd.DataFrame):
        copied_df = value.copy(deep=True)
        if any(_has_python_objects(dtype) for dtype in copied_df.dtypes):
            for col_idx, dtype in enumerate(copied_df.dtypes):
                if _has_python_objects(dtype):
                    col = copied_df.iloc[:, col_idx]
                    copied_df.isetitem(col_idx, [_copy_value(item) for item in col.tolist()])
        return copied_df
    if isinstance(value, pd.Index):
        return copy.deepcopy(value)
    if isinstance(value, Mapping):
        return {key: _copy_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_copy_value(item) for item in value)
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    return copy.deepcopy(value)


def _label(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}:{value!r}"


def _index_descriptor(index: pd.Index) -> dict[str, Any]:
    return {
        "type": type(index).__qualname__,
        "dtype": str(index.dtype),
        "names": [_label(name) for name in index.names],
        "timezone": str(getattr(index, "tz", None) or ""),
        "frequency": str(getattr(index, "freqstr", None) or ""),
    }


def _pandas_descriptor(value: pd.Series | pd.DataFrame) -> dict[str, Any]:
    if isinstance(value, pd.Series):
        schema: dict[str, Any] = {"kind": "series", "name": _label(value.name), "dtype": str(value.dtype)}
    else:
        schema = {
            "kind": "frame",
            "columns": [_label(column) for column in value.columns],
            "dtypes": [str(dtype) for dtype in value.dtypes],
        }
    schema["index"] = _index_descriptor(value.index)
    try:
        values = pd.util.hash_pandas_object(value, index=True, categorize=True).to_numpy(dtype="uint64", copy=False)
        schema["values_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
    except TypeError:
        raw_items = (
            [_descriptor(item) for item in value.tolist()]
            if isinstance(value, pd.Series)
            else [[_descriptor(item) for item in col.tolist()] for _, col in value.items()]
        )
        fallback_payload = json.dumps(
            {"index": [_descriptor(item) for item in value.index.tolist()], "values": raw_items},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        schema["values_sha256"] = hashlib.sha256(fallback_payload).hexdigest()
    return schema


def _descriptor(value: Any) -> Any:
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return _pandas_descriptor(value)
    if isinstance(value, pd.Index):
        try:
            values = pd.util.hash_pandas_object(value.to_series(index=value), index=True, categorize=True).to_numpy(
                dtype="uint64", copy=False
            )
            values_sha = hashlib.sha256(values.tobytes()).hexdigest()
        except TypeError:
            raw = json.dumps(
                [_descriptor(item) for item in value.tolist()], sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            values_sha = hashlib.sha256(raw).hexdigest()
        return {
            "kind": "index",
            "schema": _index_descriptor(value),
            "values_sha256": values_sha,
        }
    if isinstance(value, np.ndarray):
        if _has_python_objects(value.dtype):
            return {
                "kind": "ndarray",
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "elements": [_descriptor(item) for item in value.flat],
            }
        contiguous = np.ascontiguousarray(value)
        return {
            "kind": "ndarray",
            "dtype": str(value.dtype),
            "shape": value.shape,
            "values_sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        }
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("nested snapshot mappings must use string keys")
        return {key: _descriptor(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_descriptor(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return {"kind": type(value).__qualname__, "value": value.isoformat()}
    raise TypeError(f"unsupported snapshot input type: {type(value).__module__}.{type(value).__qualname__}")


def _digest(inputs: Mapping[str, Any]) -> str:
    payload = json.dumps(_descriptor(inputs), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class AnalysisSnapshot:
    """Copy-on-ingest inputs with a deterministic digest and safe materialization."""

    _inputs: Mapping[str, Any] = field(repr=False)
    digest: str

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> AnalysisSnapshot:
        if not isinstance(inputs, Mapping):
            raise TypeError("inputs must be a mapping")
        if not inputs:
            raise ValueError("inputs must not be empty")
        if any(not isinstance(key, str) or not key for key in inputs):
            raise TypeError("input names must be non-empty strings")
        copied = {key: _copy_value(value) for key, value in inputs.items()}
        return cls(_inputs=MappingProxyType(copied), digest=_digest(copied))

    def materialize(self) -> Mapping[str, Any]:
        """Return independent copies so a caller cannot mutate the snapshot."""
        return MappingProxyType({key: _copy_value(value) for key, value in self._inputs.items()})
