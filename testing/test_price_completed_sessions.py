"""Only completed sessions become stored closes (Group B, 2026-12-03).

`incremental_ingest_all_prices_yf` asked yfinance for daily bars through the current
calendar day. During market hours that returns today's candle with the latest intraday
trade as its "close", and the Monday-afternoon runs stored those on 2026-10-26, 11-16 and
11-23. The request now ends at the last session whose scheduled close plus
PRICE_CLOSE_SETTLE_HOURS has passed (utilities.time_utilities.last_completed_session), and
the provider's rows are validated again before they are written or used for the basis
factor (ingestion.fetch_prices.validate_fresh_closes).

Every test uses a stubbed provider and a pinned instant; nothing touches the network or a
real database.

Run with:  pytest testing/test_price_completed_sessions.py -v
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import duckdb
import numpy as np
import pandas as pd
import pytest

import ingestion.fetch_prices as FP
from utilities.db_utilities import create_prices_table_if_not_exists
from utilities.time_utilities import (PRICE_CLOSE_SETTLE_HOURS, last_completed_session,
                                      nyse_sessions)

REPO = os.path.join(os.path.dirname(__file__), "..")
NY = "America/New_York"
D = pd.Timestamp


def ny(s):
    return pd.Timestamp(s, tz=NY)


# ── 1. The rule: which session may be stored at a given instant ────────────────

@pytest.mark.parametrize("instant, want", [
    # an ordinary week (Mon 2026-12-07)
    ("2026-12-07 08:00", "2026-12-04"),     # Monday before the open: Friday
    ("2026-12-07 11:00", "2026-12-04"),     # Monday during trading: not Monday
    ("2026-12-07 16:00", "2026-12-04"),     # at the bell: the candle is not final
    ("2026-12-07 17:59", "2026-12-04"),     # inside the provider allowance
    ("2026-12-07 18:00", "2026-12-07"),     # close + 2 h: Monday is eligible
    ("2026-12-05 12:00", "2026-12-04"),     # Saturday
    ("2026-12-06 23:00", "2026-12-04"),     # Sunday night
    # holidays
    ("2026-11-26 20:00", "2026-11-25"),     # Thanksgiving
    ("2026-12-25 20:00", "2026-12-24"),     # Christmas: back to the (early-close) eve
    ("2026-09-07 19:00", "2026-09-04"),     # Labor Day Monday
    # early closes (13:00 ET)
    ("2026-11-27 12:00", "2026-11-25"),     # day after Thanksgiving, session open
    ("2026-11-27 14:59", "2026-11-25"),     # closed at 13:00, inside the allowance
    ("2026-11-27 15:00", "2026-11-27"),     # 13:00 + 2 h
    ("2026-12-24 15:00", "2026-12-24"),
    # daylight saving: first Monday after each transition
    ("2026-03-09 17:59", "2026-03-06"),     # EDT since Sunday Mar 8
    ("2026-03-09 18:00", "2026-03-09"),
    ("2026-11-02 17:59", "2026-10-30"),     # EST since Sunday Nov 1
    ("2026-11-02 18:00", "2026-11-02"),
])
def test_last_completed_session(instant, want):
    assert last_completed_session(ny(instant)) == D(want).date()


def test_the_rule_reads_absolute_instants():
    """22:00 UTC is 17:00 EST in December (inside the allowance) but 18:00 EDT in June."""
    assert last_completed_session(D("2026-12-07 22:00", tz="UTC")) == D("2026-12-04").date()
    assert last_completed_session(D("2026-06-08 22:00", tz="UTC")) == D("2026-06-08").date()
    assert last_completed_session(D("2026-12-07 23:30", tz="Europe/Zurich")) == D("2026-12-04").date()
    assert last_completed_session(D("2026-12-08 00:30", tz="Europe/Zurich")) == D("2026-12-07").date()
    with pytest.raises(ValueError):
        last_completed_session(D("2026-12-07 18:00"))
    assert PRICE_CLOSE_SETTLE_HOURS == 2


@pytest.mark.parametrize("host_tz", ["America/New_York", "UTC", "Europe/Zurich",
                                     "Pacific/Kiritimati", "Pacific/Honolulu"])
def test_the_rule_is_identical_on_every_host(host_tz):
    code = ("import pandas as pd; from utilities.time_utilities import last_completed_session as l; "
            "print([str(l(pd.Timestamp(t, tz='UTC'))) for t in "
            "['2026-12-07 13:00', '2026-12-07 22:30', '2026-12-07 23:30', '2026-11-27 19:30', "
            "'2026-11-27 20:30', '2026-03-09 21:30', '2026-03-09 22:30']])")
    got = subprocess.check_output([sys.executable, "-c", code], cwd=REPO, text=True,
                                  env={**os.environ, "TZ": host_tz}).strip()
    assert got == str(["2026-12-04", "2026-12-04", "2026-12-07", "2026-11-25",
                       "2026-11-27", "2026-03-06", "2026-03-09"])


# ── 2. The ingestion, with a stubbed provider ──────────────────────────────────

SESSIONS = pd.to_datetime(nyse_sessions(D("2026-09-01").date(), D("2026-12-11").date()))
TRUE_CLOSE = pd.Series(100.0 * 1.001 ** np.arange(len(SESSIONS)), index=SESSIONS)


def _db(until, overrides=None):
    """A prices table holding the true closes of every session up to `until`."""
    con = duckdb.connect(":memory:")
    create_prices_table_if_not_exists(con)
    px = TRUE_CLOSE[TRUE_CLOSE.index <= D(until)].copy()
    for d, p in (overrides or {}).items():
        px[D(d)] = p
    df = pd.DataFrame({"stock": "AAA", "date": px.index.date, "price": px.values,
                       "ingested_at": pd.Timestamp("2026-11-01")})
    con.register("t", df); con.execute("INSERT INTO prices SELECT * FROM t"); con.unregister("t")
    return con


class Provider:
    """Stub for FP._download_closes. honest=True respects yfinance's exclusive `end`;
    honest=False returns everything it has, including the session in progress."""
    def __init__(self, monkeypatch, prices=None, honest=True, extra=None):
        self.calls = []
        self.frame = pd.DataFrame({"stock": "AAA", "date": (prices if prices is not None else TRUE_CLOSE).index,
                                   "price": (prices if prices is not None else TRUE_CLOSE).values})
        if extra is not None:
            self.frame = pd.concat([self.frame, extra], ignore_index=True)
        self.honest = honest
        monkeypatch.setattr(FP, "read_stocks_to_fetch", lambda con, active_only=False: ["AAA"])
        monkeypatch.setattr(FP, "_download_closes", self)

    def __call__(self, tickers, start, end):
        self.calls.append((D(start), D(end)))
        f = self.frame[self.frame["date"] >= D(start)]
        return (f[f["date"] < D(end)] if self.honest else f).copy()


def _stored(con):
    return (con.execute("SELECT date, price FROM prices WHERE stock = 'AAA' ORDER BY date").df()
            .assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["price"])


def _intraday(true_close, drift=0.017):
    return true_close * (1 + drift)


def test_monday_during_trading_stores_through_friday_and_asks_for_nothing_later(monkeypatch):
    con = _db("2026-11-30")
    prov = Provider(monkeypatch)
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 11:00"))
    assert prov.calls[0][1] == D("2026-12-05")               # exclusive end: Friday included
    assert _stored(con).index.max() == D("2026-12-04")


def test_monday_before_the_open_stores_through_friday(monkeypatch):
    con = _db("2026-11-30")
    Provider(monkeypatch)
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 08:00"))
    assert _stored(con).index.max() == D("2026-12-04")


def test_after_the_close_and_the_allowance_monday_is_stored(monkeypatch):
    con = _db("2026-11-30")
    prov = Provider(monkeypatch)
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 17:30"))
    assert _stored(con).index.max() == D("2026-12-04")
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 18:30"))
    assert prov.calls[-1][1] == D("2026-12-08")
    assert _stored(con).index.max() == D("2026-12-07")
    assert _stored(con)[D("2026-12-07")] == TRUE_CLOSE[D("2026-12-07")]


@pytest.mark.parametrize("instant, through", [
    ("2026-12-05 12:00", "2026-12-04"),    # weekend
    ("2026-11-26 20:00", "2026-11-25"),    # Thanksgiving
    ("2026-11-27 14:00", "2026-11-25"),    # early close, inside the allowance
    ("2026-11-27 15:30", "2026-11-27"),    # early close, after it
    ("2026-11-02 17:00", "2026-10-30"),    # first EST Monday, before close + 2 h
])
def test_weekends_holidays_early_closes_and_dst(monkeypatch, instant, through):
    con = _db("2026-10-20")
    prov = Provider(monkeypatch, honest=False)               # even a provider ignoring `end`
    FP.incremental_ingest_all_prices_yf(con, now=ny(instant))
    assert prov.calls[0][1] == D(through) + pd.Timedelta(days=1)
    assert _stored(con).index.max() == D(through)


def test_a_provider_that_ignores_the_end_date_writes_nothing_incomplete(monkeypatch, caplog):
    """The provider returns today's partial candle, a future date, a weekend, a holiday,
    a missing and a non-positive price, and a conflicting duplicate. None is stored."""
    con = _db("2026-11-30")
    junk = pd.DataFrame({"stock": "AAA", "date": [D("2026-12-07"), D("2026-12-12"),
                                                  D("2026-11-26"), D("2026-12-01")],
                         "price": [_intraday(TRUE_CLOSE[D("2026-12-07")]), 1.0, 1.0, 55.0]})
    prices = TRUE_CLOSE.copy()
    prices[D("2026-12-02")] = np.nan
    prices[D("2026-12-03")] = -1.0
    prov = Provider(monkeypatch, prices=prices, honest=False, extra=junk)
    with caplog.at_level("WARNING"):
        FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 11:00"))
    px = _stored(con)
    assert px.index.max() == D("2026-12-04")
    assert D("2026-12-07") not in px.index and D("2026-11-26") not in px.index
    assert D("2026-12-01") not in px.index or px[D("2026-12-01")] == TRUE_CLOSE[D("2026-12-01")]
    assert (px > 0).all() and px.notna().all()
    assert "rejected before writing" in caplog.text


def test_a_bad_provider_row_cannot_set_the_basis_factor(monkeypatch):
    """The factor comes from the earliest date both hold. A zero or conflicting price there
    would rescale all older history; it is rejected first, so the factor stays 1."""
    con = _db("2026-12-04")
    before = _stored(con)
    first = D("2026-10-20")
    prices = TRUE_CLOSE.copy()
    prices[first] = 0.0
    dup = pd.DataFrame({"stock": "AAA", "date": [D("2026-10-21")], "price": [42.0]})
    Provider(monkeypatch, prices=prices, honest=False, extra=dup)
    res = FP.incremental_ingest_all_prices_yf(con, since=str(first.date()), now=ny("2026-12-07 11:00"))
    assert res[0]["factor"] == 1.0
    assert con.execute("SELECT COUNT(*) FROM price_basis_log").fetchone()[0] == 0
    after = _stored(con)
    assert (after.loc[before.index[before.index < first]] == before[before.index < first]).all()
    assert after[first] == before[first]                     # stored row kept, not zeroed


def test_previously_contaminated_closes_are_corrected_once_final(monkeypatch):
    """Rows written mid-session before this fix (2026-11-16, 11-23 style) are replaced by
    the final close on the next run that covers them; nothing older moves."""
    bad = {"2026-11-23": _intraday(TRUE_CLOSE[D("2026-11-23")]),
           "2026-11-30": _intraday(TRUE_CLOSE[D("2026-11-30")], -0.012)}
    con = _db("2026-11-30", overrides=bad)
    Provider(monkeypatch)
    res = FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 11:00"))
    assert res[0]["factor"] == 1.0
    px = _stored(con)
    for d in bad:
        assert px[D(d)] == TRUE_CLOSE[D(d)]
    np.testing.assert_array_equal(px.values, TRUE_CLOSE[TRUE_CLOSE.index <= D("2026-12-04")].values)


def test_split_reconciliation_and_missing_sessions_still_work_mid_session(monkeypatch):
    """A 2:1 split after the stored rows were written, and a three-session hole, repaired
    by a run made during trading — without storing the session in progress."""
    con = _db("2026-11-20")
    for d in ("2026-11-10", "2026-11-11", "2026-11-12"):
        con.execute("DELETE FROM prices WHERE date = ?", [D(d).date()])
    split = TRUE_CLOSE / 2.0
    Provider(monkeypatch, prices=split)
    res = FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 11:00"))
    assert res[0]["factor"] == pytest.approx(0.5)
    px = _stored(con)
    want = split[split.index <= D("2026-12-04")]
    assert list(px.index) == list(want.index)
    np.testing.assert_allclose(px.values, want.values, rtol=1e-12)


def test_repeated_ingestion_is_idempotent_within_tolerance(monkeypatch):
    con = _db("2026-11-30")
    Provider(monkeypatch)
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 19:00"))
    first = _stored(con)
    noisy = TRUE_CLOSE * (1 + 3e-8 * np.sin(np.arange(len(TRUE_CLOSE))))   # download noise
    Provider(monkeypatch, prices=noisy)
    for _ in range(2):
        res = FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-07 19:00"))
        assert res[0]["factor"] == 1.0
    again = _stored(con)
    assert list(again.index) == list(first.index)
    assert np.max(np.abs(again / first - 1)) <= FP.BASIS_REL_TOL
    assert con.execute("SELECT COUNT(*) FROM (SELECT stock, date FROM prices "
                       "GROUP BY 1, 2 HAVING COUNT(*) > 1)").fetchone()[0] == 0


def test_the_since_repair_path_follows_the_same_rule(monkeypatch):
    con = _db("2026-11-30", overrides={"2026-11-23": _intraday(TRUE_CLOSE[D("2026-11-23")])})
    prov = Provider(monkeypatch, honest=False)
    FP.incremental_ingest_all_prices_yf(con, since="2026-09-01", now=ny("2026-12-07 11:00"))
    assert prov.calls[0] == (D("2026-09-01"), D("2026-12-05"))
    px = _stored(con)
    assert px.index.max() == D("2026-12-04") and px[D("2026-11-23")] == TRUE_CLOSE[D("2026-11-23")]


def test_today_only_ever_caps_the_completed_session(monkeypatch):
    """`today=` (reproducible repairs) can hold ingestion back, never push it forward."""
    con = _db("2026-11-20")
    prov = Provider(monkeypatch, honest=False)
    FP.incremental_ingest_all_prices_yf(con, today="2026-11-29", now=ny("2026-12-07 11:00"))
    assert _stored(con).index.max() == D("2026-11-27")
    FP.incremental_ingest_all_prices_yf(con, today="2026-12-09", now=ny("2026-12-07 11:00"))
    assert _stored(con).index.max() == D("2026-12-04")
    assert prov.calls[-1][1] == D("2026-12-05")


@pytest.fixture
def host_tz(monkeypatch):
    def set_tz(name):
        monkeypatch.setenv("TZ", name); time.tzset()
    yield set_tz
    monkeypatch.undo(); time.tzset()


def test_the_same_instant_stores_the_same_rows_on_every_host(monkeypatch, host_tz):
    results = {}
    for tz in ("America/New_York", "UTC", "Europe/Zurich"):
        host_tz(tz)
        con = _db("2026-11-30")
        Provider(monkeypatch, honest=False)
        FP.incremental_ingest_all_prices_yf(con, now=D("2026-12-07 22:30", tz="UTC"))  # 17:30 EST
        results[tz] = _stored(con)
    for px in results.values():
        pd.testing.assert_series_equal(px, results["America/New_York"])
    assert results["UTC"].index.max() == D("2026-12-04")


def test_validate_fresh_closes_reports_what_it_dropped():
    fresh = pd.DataFrame({"stock": ["A"] * 6,
                          "date": [D("2026-12-03"), D("2026-12-04"), D("2026-11-28"),
                                   D("2026-12-07"), D("2026-12-04"), D("2026-12-02")],
                          "price": [10.0, 11.0, 11.0, 12.0, 11.0, np.inf]})
    kept, dropped = FP.validate_fresh_closes(fresh, D("2026-12-04"))
    assert sorted(kept["date"]) == [D("2026-12-03"), D("2026-12-04")]
    assert dropped == {"after_last_completed_session": 1, "not_an_nyse_session": 1,
                       "missing_or_non_positive_price": 1}
