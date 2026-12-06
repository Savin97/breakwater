"""The basis factor for older history must be established by the overlap (2026-12-03).

`reconcile_stock_prices` took the factor that rescales every stored row before the fetched
window from ONE row: the earliest date both the DB and the download hold. If that stored
row is wrong — a mid-session close stored by the old code on 2026-10-26, 11-16 or 11-23,
or a price the provider later corrected — the error is multiplied into the whole older
history and the seam return keeps it forever (later windows never reach back). On the
2026-12-03 data a routine run whose window started on 2026-10-26 did this to 164 stocks,
up to 4%.

Now the first BASIS_EVIDENCE_SESSIONS common sessions must agree on the factor within
BASIS_EVIDENCE_TOL; otherwise the stock is left unchanged, the problem is recorded in
price_integrity_issues, stage 2 refuses to build anything, and only a reconciliation
reaching back at least as far (the extended repair) clears it. Ordinary ingestion also
refuses the legacy DB until the one-time repair has run.

Every test uses a stubbed provider and an in-memory DB; nothing touches the network.

Run with:  pytest testing/test_price_basis_evidence.py -v
"""
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import duckdb
import numpy as np
import pandas as pd
import pytest

import ingestion.fetch_prices as FP
from utilities.db_utilities import (PRICE_ISSUES_TABLE, PriceIntegrityError,
                                    assert_no_open_price_issues,
                                    create_prices_table_if_not_exists)
from utilities.time_utilities import nyse_sessions

D = pd.Timestamp
NY = "America/New_York"
SESSIONS = pd.to_datetime(nyse_sessions(D("2026-08-03").date(), D("2026-12-11").date()))
rng = np.random.default_rng(7)
TRUE = pd.Series(100.0 * np.cumprod(1 + rng.normal(0, 0.012, len(SESSIONS))), index=SESSIONS)
MONDAY = D("2026-10-26")                     # a mid-session close was stored for it
# 2026-12-10 19:00 NY: last completed session Dec 10; 45-day window starts on Oct 26.
RUN_AT = D("2026-12-10 19:00", tz=NY)
DIVIDEND = 0.98                              # provider re-adjusted history since storage


def ny(s):
    return D(s, tz=NY)


def _db(stored: pd.Series, stock="AAA", con=None):
    con = con or duckdb.connect(":memory:")
    create_prices_table_if_not_exists(con)
    df = pd.DataFrame({"stock": stock, "date": stored.index.date, "price": stored.values,
                       "ingested_at": D("2026-12-01")})
    con.register("t", df); con.execute("INSERT INTO prices SELECT * FROM t"); con.unregister("t")
    return con


def _provider(monkeypatch, series: dict, active=None):
    frame = pd.concat([pd.DataFrame({"stock": s, "date": p.index, "price": p.values})
                       for s, p in series.items()], ignore_index=True)
    monkeypatch.setattr(FP, "read_stocks_to_fetch",
                        lambda con, active_only=False: list(active or series))
    calls = []

    def download(tickers, start, end):
        calls.append((list(tickers), D(start), D(end)))
        f = frame[frame["stock"].isin(tickers) & (frame["date"] >= D(start))]
        return f[f["date"] < D(end)].copy()
    monkeypatch.setattr(FP, "_download_closes", download)
    return calls


def _px(con, stock="AAA"):
    return (con.execute("SELECT date, price FROM prices WHERE stock = ? ORDER BY date", [stock]).df()
            .assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["price"])


def _issues(con):
    return con.execute(f"SELECT stock, window_start FROM {PRICE_ISSUES_TABLE} ORDER BY stock").fetchall()


def _contaminated_db(until="2026-12-09"):
    """True closes through `until`, except the mid-session Monday (1.7% off its close)."""
    stored = TRUE[TRUE.index <= D(until)].copy()
    stored[MONDAY] *= 1.017
    return stored


# ── 1. The failure, reproduced deterministically ───────────────────────────────

def test_the_old_one_row_factor_bakes_a_wrong_first_row_into_history():
    """The defect itself: the factor fresh/stored on the first common date. With the
    mid-session Monday as that date, every older row is scaled by 0.98/1.017 instead of
    0.98, and the Friday -> Monday return is 1.7% wrong for good."""
    stored = _contaminated_db()
    fresh = TRUE[TRUE.index >= MONDAY] * DIVIDEND
    old_factor = fresh[MONDAY] / stored[MONDAY]                 # the old rule
    history = stored[stored.index < MONDAY] * old_factor
    friday = history.index[-1]
    seam = fresh[MONDAY] / history[friday] - 1
    truth = TRUE[MONDAY] / TRUE[friday] - 1
    assert seam - truth == pytest.approx(0.017 * (1 + truth), rel=1e-9)
    assert abs(seam - truth) > 0.016


def test_an_incorrect_first_overlap_price_is_refused_not_rescaled(monkeypatch):
    con = _db(_contaminated_db())
    before = _px(con)
    _provider(monkeypatch, {"AAA": TRUE * DIVIDEND})
    res = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert res == []                                            # nothing applied
    pd.testing.assert_series_equal(before, _px(con))            # stock left unchanged
    assert _issues(con) == [("AAA", MONDAY.date())]
    assert con.execute("SELECT COUNT(*) FROM price_basis_log").fetchone()[0] == 0
    with pytest.raises(PriceIntegrityError, match="AAA .*window from 2026-10-26"):
        assert_no_open_price_issues(con)                        # stage 2 refuses


def test_the_pure_rule_names_the_disagreeing_sessions():
    stored = _contaminated_db().rename("price").rename_axis("date").reset_index()
    fresh = (TRUE[TRUE.index >= MONDAY] * DIVIDEND).rename("price").rename_axis("date").reset_index()
    with pytest.raises(FP.UnverifiedBasisError, match="2026-10-26 x0.963618.*2026-10-27 x0.980000"):
        FP.reconcile_stock_prices(stored, fresh)


def test_a_corrected_first_price_is_refused_the_same_way(monkeypatch):
    """The provider later revised the close of the first common session (not ours to
    know which is right): one row disagreeing with the next two is refused."""
    con = _db(TRUE[TRUE.index <= D("2026-12-09")])
    revised = TRUE.copy(); revised[MONDAY] *= 1.004
    _provider(monkeypatch, {"AAA": revised})
    FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert _issues(con) == [("AAA", MONDAY.date())]


# ── 2. Legitimate adjustments still go through ─────────────────────────────────

def _assert_one_factor(con, stored, factor, window_start):
    px = _px(con)
    old = stored[stored.index < window_start]
    np.testing.assert_allclose(px[old.index], old.values * factor, rtol=1e-12)
    np.testing.assert_allclose(px[old.index].pct_change().dropna(),
                               old.pct_change().dropna(), atol=1e-12)


def test_a_genuine_split_rescales_history_and_removes_the_seam(monkeypatch):
    stored = TRUE[TRUE.index <= D("2026-12-09")]
    con = _db(stored)
    _provider(monkeypatch, {"AAA": TRUE / 2})                   # 2:1 split since
    [r] = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert r["factor"] == pytest.approx(0.5)
    _assert_one_factor(con, stored, 0.5, MONDAY)
    px = _px(con)
    np.testing.assert_allclose(px.pct_change().dropna(), TRUE[TRUE.index <= D("2026-12-10")]
                               .pct_change().dropna(), atol=1e-12)
    assert _issues(con) == []


def test_a_genuine_dividend_adjustment_rescales_history(monkeypatch):
    stored = TRUE[TRUE.index <= D("2026-12-09")]
    con = _db(stored)
    _provider(monkeypatch, {"AAA": TRUE * DIVIDEND})
    [r] = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert r["factor"] == pytest.approx(DIVIDEND)
    _assert_one_factor(con, stored, DIVIDEND, MONDAY)
    assert _issues(con) == []


def test_several_basis_changes_inside_the_window_are_not_outvoted(monkeypatch):
    """The stored series changes basis twice INSIDE the window (an unadjusted split, then a
    dividend, appended by the old code). The first three common sessions agree, so the
    factor for the older history is established; the later rows are replaced. A median of
    all overlap ratios would have picked the wrong basis."""
    stored = TRUE[TRUE.index <= D("2026-12-09")].copy()
    w = stored.index[stored.index >= MONDAY]
    stored[w[6:]] *= 2.0                                        # stored on another basis
    stored[w[15:]] *= 1.03
    con = _db(stored)
    _provider(monkeypatch, {"AAA": TRUE * DIVIDEND})
    common = (TRUE * DIVIDEND)[w] / stored[w]
    assert common.median() != pytest.approx(DIVIDEND)           # a median would be wrong
    [r] = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert r["factor"] == pytest.approx(DIVIDEND)
    np.testing.assert_allclose(_px(con).values, (TRUE * DIVIDEND)[_px(con).index].values, rtol=1e-12)


def test_a_basis_change_at_the_seam_itself_is_refused(monkeypatch):
    """Stored history changes basis between the first and second common session: which
    factor belongs to the older rows cannot be told from the overlap."""
    stored = TRUE[TRUE.index <= D("2026-12-09")].copy()
    stored[stored.index > MONDAY] *= 2.0
    con = _db(stored)
    _provider(monkeypatch, {"AAA": TRUE})
    FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert _issues(con) == [("AAA", MONDAY.date())]


# ── 3. Thin or contradictory evidence ──────────────────────────────────────────

def _frame(s):
    return s.rename("price").rename_axis("date").reset_index()


def test_insufficient_overlap_is_refused():
    stored = _frame(TRUE.iloc[:22])
    fresh = _frame(TRUE.iloc[20:30] * 0.5)                      # two common sessions
    with pytest.raises(FP.UnverifiedBasisError, match="only 2 common session"):
        FP.reconcile_stock_prices(stored, fresh)


@pytest.mark.parametrize("bump", [(0, 1.01), (1, 1.01), (2, 1.01), (2, 0.995)])
def test_contradictory_evidence_is_refused(bump):
    i, k = bump
    stored = TRUE.iloc[:40].copy()
    stored.iloc[20 + i] *= k
    with pytest.raises(FP.UnverifiedBasisError, match="disagree on the basis factor"):
        FP.reconcile_stock_prices(_frame(stored), _frame(TRUE.iloc[20:] * 0.9))


def test_no_overlap_keeps_its_existing_handling(monkeypatch):
    """Unchanged since 2026-10-15: no common date is a logged warning, not an issue."""
    con = _db(TRUE.iloc[:10])
    _provider(monkeypatch, {"AAA": TRUE.iloc[60:]})
    assert FP.incremental_ingest_all_prices_yf(con, since="2026-10-01", now=RUN_AT) == []
    assert _issues(con) == []


# ── 4. Noise and small, accepted differences ───────────────────────────────────

def test_download_noise_is_accepted_and_leaves_history_alone(monkeypatch):
    stored = TRUE[TRUE.index <= D("2026-12-09")]
    con = _db(stored)
    noise = 1 + np.random.default_rng(1).uniform(-3e-7, 3e-7, len(TRUE))
    _provider(monkeypatch, {"AAA": TRUE * noise})
    [r] = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert r["factor"] == 1.0 and r["rescaled"] == 0
    old = stored.index[stored.index < MONDAY]
    np.testing.assert_array_equal(_px(con)[old].values, stored[old].values)
    assert _issues(con) == []


def test_a_difference_inside_the_tolerance_is_accepted_and_logged(monkeypatch, caplog):
    """Alpha Vantage vs Yahoo dividend adjustments differ by up to 2.9e-4 (measured): the
    factor is accepted — the seam moves by < 0.05% — and the spread is logged."""
    stored = TRUE[TRUE.index <= D("2026-12-09")].copy()
    stored[stored.index > MONDAY] *= 1 + 2e-4
    con = _db(stored)
    _provider(monkeypatch, {"AAA": TRUE})
    with caplog.at_level(logging.WARNING):
        [r] = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert r["factor"] == 1.0
    assert "agree within 2.0e-04" in caplog.text
    assert _issues(con) == []


# ── 5. Missing sessions, repeated runs ─────────────────────────────────────────

def test_missing_sessions_are_still_restored(monkeypatch):
    stored = TRUE[TRUE.index <= D("2026-12-09")]
    holes = stored.index[stored.index >= D("2026-11-16")][:3]
    con = _db(stored.drop(holes))
    _provider(monkeypatch, {"AAA": TRUE})
    FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    px = _px(con)
    assert set(holes) <= set(px.index)
    np.testing.assert_allclose(px[holes].values, TRUE[holes].values, rtol=1e-12)


def test_repeated_reconciliation_is_idempotent(monkeypatch):
    con = _db(TRUE[TRUE.index <= D("2026-12-09")])
    _provider(monkeypatch, {"AAA": TRUE * DIVIDEND})
    FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    once = _px(con)
    [r] = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert r["factor"] == 1.0
    pd.testing.assert_series_equal(once, _px(con))
    assert _issues(con) == []


# ── 6. Clearing a recorded problem ─────────────────────────────────────────────

def test_only_a_window_reaching_back_far_enough_clears_the_problem(monkeypatch):
    con = _db(_contaminated_db())
    _provider(monkeypatch, {"AAA": TRUE * DIVIDEND})
    FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert _issues(con) == [("AAA", MONDAY.date())]
    # a later routine run (window from Nov 2: clean evidence) updates prices but the
    # Oct 26 row lies before its window — the problem stays recorded
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-17 19:00"))
    assert _issues(con) == [("AAA", MONDAY.date())]
    with pytest.raises(PriceIntegrityError):
        assert_no_open_price_issues(con)
    # the extended repair from an earlier, clean session fixes the row and clears it
    FP.incremental_ingest_all_prices_yf(con, since="2026-10-01", stocks=["AAA"],
                                        now=ny("2026-12-17 19:00"))
    assert _issues(con) == []
    assert_no_open_price_issues(con)
    px = _px(con)
    np.testing.assert_allclose(px.pct_change().dropna(),
                               TRUE[px.index].pct_change().dropna(), atol=1e-12)


def test_other_stocks_are_reconciled_while_one_is_refused(monkeypatch):
    con = _db(_contaminated_db(), "BAD")
    _db(TRUE[TRUE.index <= D("2026-12-09")], "GOOD", con=con)
    _provider(monkeypatch, {"BAD": TRUE * DIVIDEND, "GOOD": TRUE * DIVIDEND})
    res = FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert [r["stock"] for r in res] == ["GOOD"]
    assert _issues(con) == [("BAD", MONDAY.date())]


# ── 7. Ordinary ingestion on the unrepaired legacy DB ──────────────────────────

def _legacy_db():
    """Alpha Vantage history through 2026-02-11, then old yfinance appends, among them a
    mid-session Monday — the production DB's shape before the one-time repair."""
    av = pd.Series(50.0 * np.cumprod(1 + rng.normal(0, 0.01, 60)),
                   index=pd.to_datetime(nyse_sessions(D("2025-11-12").date(), D("2026-02-11").date()))[-60:])
    con = _db(av)
    _db(_contaminated_db(), con=con)
    return con


def test_ordinary_ingestion_refuses_the_unrepaired_legacy_db(monkeypatch):
    con = _legacy_db()
    before = _px(con)
    calls = _provider(monkeypatch, {"AAA": TRUE})
    with pytest.raises(FP.PriceRepairRequired, match='since="2026-02-09"'):
        FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert calls == []                                          # nothing fetched
    pd.testing.assert_series_equal(before, _px(con))            # nothing written


@pytest.mark.parametrize("since", ["2026-06-01", "2026-02-10"])
def test_a_shorter_repair_does_not_count(monkeypatch, since):
    con = _legacy_db()
    _provider(monkeypatch, {"AAA": TRUE})
    with pytest.raises(FP.PriceRepairRequired):
        FP.incremental_ingest_all_prices_yf(con, since=since, now=RUN_AT)


def test_the_repair_records_itself_and_then_ordinary_ingestion_runs(monkeypatch):
    con = _legacy_db()
    _provider(monkeypatch, {"AAA": pd.concat([_px(con)[_px(con).index <= D("2026-02-11")],
                                             TRUE[TRUE.index > D("2026-02-11")]])})
    FP.incremental_ingest_all_prices_yf(con, since="2026-02-09", now=RUN_AT)
    marker = con.execute("SELECT name, since, through FROM price_repairs").fetchall()
    assert marker == [(FP.REPAIR_NAME, D("2026-02-09").date(), D("2026-12-10").date())]
    assert _px(con)[MONDAY] == pytest.approx(TRUE[MONDAY])      # the Monday is repaired
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-17 19:00"))   # allowed now
    assert _issues(con) == []


def test_a_targeted_repair_does_not_mark_the_db_repaired(monkeypatch):
    con = _legacy_db()
    _provider(monkeypatch, {"AAA": TRUE})
    FP.incremental_ingest_all_prices_yf(con, since="2026-02-09", stocks=["AAA"], now=RUN_AT)
    assert con.execute("SELECT COUNT(*) FROM price_repairs").fetchone()[0] == 0


def test_a_db_built_by_this_code_is_not_legacy(monkeypatch):
    """An empty DB loads everything from the start: that run is the repair, and the DB
    (history on both sides of 2026-02-11) is not refused afterwards."""
    days = pd.to_datetime(nyse_sessions(D("2026-01-02").date(), D("2026-12-11").date()))
    full = pd.Series(80.0 * np.cumprod(1 + rng.normal(0, 0.01, len(days))), index=days)
    con = duckdb.connect(":memory:")
    _provider(monkeypatch, {"AAA": full})
    monkeypatch.setattr(FP, "STOCKS_START_DATE", "2026-01-02")
    FP.incremental_ingest_all_prices_yf(con, now=RUN_AT)
    assert con.execute("SELECT COUNT(*) FROM price_repairs").fetchone()[0] == 1
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-17 19:00"))   # not refused


def test_stage2_checks_for_open_issues_before_reading_prices():
    import inspect
    from pipeline import stage2
    src = inspect.getsource(stage2.stage2)
    assert src.index("assert_no_open_price_issues(con)") < src.index("incremental_of_full_ingestion_from_db(con")
