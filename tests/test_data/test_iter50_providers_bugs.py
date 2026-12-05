from __future__ import annotations

import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from fincore.data.providers import AkShareProvider, TushareProvider, YahooFinanceProvider


def test_validate_dates_rejects_nat_and_mixed_timezones() -> None:
    provider = YahooFinanceProvider(client=SimpleNamespace(fetch=lambda *_a, **_k: pd.DataFrame()))
    with pytest.raises(ValueError, match="Invalid date values"):
        provider.validate_dates("NaT", "2024-01-10")
    with pytest.raises(ValueError, match="compatible timezones"):
        provider.validate_dates(pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-01-10"))


def test_tushare_fetch_adjust_false_keeps_adj_close_column(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyPro:
        def daily(self, ts_code: str, start_date: str, end_date: str, adj: str) -> pd.DataFrame:
            assert adj == ""
            return pd.DataFrame(
                {
                    "trade_date": ["20240102", "20240103"],
                    "open": [10.0, 10.5],
                    "high": [11.0, 11.2],
                    "low": [9.8, 10.1],
                    "close": [10.2, 10.8],
                    "vol": [1000, 1200],
                }
            )

    monkeypatch.setitem(sys.modules, "tushare", SimpleNamespace(pro_api=lambda _tok: _DummyPro()))
    provider = TushareProvider(token="tok")
    df = provider.fetch("000001.SZ", start="2024-01-01", end="2024-01-31", adjust=False)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    assert df["Adj Close"].tolist() == [10.2, 10.8]


def test_yahoo_finance_forwards_auto_adjust_and_client_get_info(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_kwargs: dict[str, object] = {}

    class _Ticker:
        def history(self, **kwargs: object) -> pd.DataFrame:
            seen_kwargs.update(kwargs)
            return pd.DataFrame({"Close": [100.0]}, index=pd.date_range("2024-01-02", periods=1))

    provider = YahooFinanceProvider(client=SimpleNamespace(get_info=lambda sym: {"symbol": sym, "name": "StubCorp"}))
    assert provider.get_info("AAPL") == {"symbol": "AAPL", "name": "StubCorp"}

    yf_provider = YahooFinanceProvider(client=SimpleNamespace())
    monkeypatch.setattr(yf_provider, "_client", None)
    monkeypatch.setattr(yf_provider, "_yf", SimpleNamespace(Ticker=lambda _s: _Ticker()))
    yf_provider.fetch("AAPL", start="2024-01-01", end="2024-01-10", adjust=False)
    assert seen_kwargs.get("auto_adjust") is False


def test_akshare_get_info_supports_two_column_dataframe(monkeypatch: pytest.MonkeyPatch) -> None:
    info_df = pd.DataFrame(
        {
            "item": ["股票简称", "交易所", "行业"],
            "value": ["平安银行", "SZSE", "银行"],
        }
    )
    monkeypatch.setitem(
        sys.modules,
        "akshare",
        SimpleNamespace(
            stock_zh_a_hist=lambda **_k: pd.DataFrame(),
            stock_individual_info_em=lambda symbol: info_df,
        ),
    )
    provider = AkShareProvider()
    assert provider.get_info("000001") == {
        "symbol": "000001",
        "name": "平安银行",
        "exchange": "SZSE",
        "industry": "银行",
    }
