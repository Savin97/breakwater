"""The one-time legacy price repair is recorded PER STOCK (2026-12-06).

The 2026-12-03 code wrote one database-wide marker at the end of the repair run, even when
some stocks were not repaired (AES: Yahoo returned no data). Ordinary ingestion then saw the
marker and, when AES came back, reconciled only its recent 45-day window: its older legacy
rows (old yfinance appends, the mid-session Mondays outside the window) were never
repaired, and its calls were scored from them.

Now a stock is repaired only when a reconciliation whose window starts on or before
2026-02-09 (or a full first load) SUCCEEDS for it, recorded in `price_repaired_stocks` in the
same transaction as its prices. Until then every ingestion run gives it the repair window
again, the event frame withholds its unverified outcomes, and an active one's upcoming call
is Unscored by Model B's own rule. The database-wide row only says the full repair RUN
happened (it unlocks ordinary ingestion).

Run with:  pytest testing/test_price_repair_status.py -v
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import duckdb
import numpy as np
import pandas as pd
import pytest

import ingestion.fetch_prices as FP
from pipeline.events import UNREPAIRED_STATUS, withhold_unrepaired_outcomes
from scoring import model_b as B
from testing.test_price_basis_evidence import MONDAY, RUN_AT, TRUE, _db, _issues, ny
from utilities.db_utilities import (REPAIRED_STOCKS_TABLE, assert_no_open_price_issues,
                                    stocks_requiring_repair)
from utilities.time_utilities import nyse_sessions

D = pd.Timestamp
AV_DAYS = pd.to_datetime(nyse_sessions(D("2025-11-12").date(), D("2026-02-11").date()))[-60:]
LATER = ny("2026-12-17 19:00")


def _av(seed):
    r = np.random.default_rng(seed)
    return pd.Series(50.0 * np.cumprod(1 + r.normal(0, 0.01, len(AV_DAYS))), index=AV_DAYS)


AV = {s: _av(i) for i, s in enumerate(["AAA", "AES", "BBB", "ZZZ"])}


def _legacy(stocks=("AAA", "AES", "BBB")):
    """The production shape: Alpha Vantage rows through 2026-02-11, then legacy yfinance
    appends from August with the mid-session Monday 2026-10-26 (1.7% off)."""
    con = None
    for s in stocks:
        con = _db(AV[s], s, con=con)
        tail = TRUE[TRUE.index <= D("2026-12-09")].copy()
        tail[MONDAY] *= 1.017
        _db(tail, s, con=con)
    return con


def _truth(s):
    """What Yahoo serves today: the same Alpha Vantage closes, then the true closes."""
    return pd.concat([AV[s], TRUE])


class Provider:
    """Stub for FP._download_closes; `serve` = tickers it has data for, `fail` = tickers
    whose batch raises, `interrupt` = ticker on which the process dies."""
    def __init__(self, monkeypatch, active, serve=None, fail=(), interrupt=None):
        self.active, self.serve = list(active), set(serve if serve is not None else active)
        self.fail, self.interrupt, self.calls = set(fail), interrupt, []
        monkeypatch.setattr(FP, "read_stocks_to_fetch", lambda con, active_only=False: list(self.active))
        monkeypatch.setattr(FP, "_download_closes", self)
        monkeypatch.setattr(FP, "BATCH_SIZE", 1)          # one stock per batch

    def __call__(self, tickers, start, end):
        self.calls.append((tickers[0], D(start)))
        if self.interrupt in tickers:
            raise KeyboardInterrupt("process killed mid-repair")
        if self.fail & set(tickers):
            raise RuntimeError("provider batch failed")
        frames = [pd.DataFrame({"stock": s, "date": _truth(s).index, "price": _truth(s).values})
                  for s in tickers if s in self.serve]
        if not frames:
            return pd.DataFrame(columns=["stock", "date", "price"])
        f = pd.concat(frames, ignore_index=True)
        f = f[f["date"] >= D(start)]
        return f[f["date"] < D(end)].copy()

    def start_for(self, stock):
        return [s for t, s in self.calls if t == stock][-1]


def _repaired(con):
    return {r[0] for r in con.execute(f"SELECT stock FROM {REPAIRED_STOCKS_TABLE}").fetchall()}


def _marker(con):
    return con.execute("SELECT reconciled, not_reconciled FROM price_repairs").fetchall()


def _px(con, s):
    return (con.execute("SELECT date, price FROM prices WHERE stock = ? ORDER BY date", [s]).df()
            .assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["price"])


def _repair(con, **kw):
    return FP.incremental_ingest_all_prices_yf(con, since="2026-02-09", now=RUN_AT, **kw)


# ── 1. The repair run, complete and partial ────────────────────────────────────

def test_a_complete_repair_records_every_stock(monkeypatch):
    con = _legacy()
    Provider(monkeypatch, ["AAA", "AES", "BBB"])
    assert stocks_requiring_repair(con) == {"AAA", "AES", "BBB"}
    _repair(con)
    assert _repaired(con) == {"AAA", "AES", "BBB"}
    assert stocks_requiring_repair(con) == set()
    assert _marker(con) == [(3, "")]
    assert _px(con, "AAA")[MONDAY] == pytest.approx(TRUE[MONDAY])


def test_a_stock_with_no_data_stays_unrepaired_and_the_marker_says_so(monkeypatch):
    con = _legacy()
    Provider(monkeypatch, ["AAA", "AES", "BBB"], serve={"AAA", "BBB"})
    _repair(con)
    assert stocks_requiring_repair(con) == {"AES"}
    assert _marker(con) == [(2, "AES")]                          # not "everything repaired"
    assert _px(con, "AES")[MONDAY] == pytest.approx(TRUE[MONDAY] * 1.017)   # untouched
    assert_no_open_price_issues(con)          # unavailable is not an integrity failure


def test_a_failed_provider_batch_leaves_its_stocks_unrepaired(monkeypatch):
    con = _legacy()
    Provider(monkeypatch, ["AAA", "AES", "BBB"], fail={"BBB"})
    _repair(con)
    assert stocks_requiring_repair(con) == {"BBB"}
    assert _marker(con) == [(2, "BBB")]


# ── 2. Back to ordinary ingestion ──────────────────────────────────────────────

def test_an_unavailable_stock_gets_the_repair_when_it_comes_back(monkeypatch):
    con = _legacy()
    p = Provider(monkeypatch, ["AAA", "AES", "BBB"], serve={"AAA", "BBB"})
    _repair(con)
    # an ordinary run while AES is still unavailable: the others go routine, AES asks
    # for the repair window and stays unrepaired
    FP.incremental_ingest_all_prices_yf(con, now=LATER)
    assert p.start_for("AAA") > D("2026-10-01")
    assert p.start_for("AES") == D("2026-02-09")
    assert stocks_requiring_repair(con) == {"AES"}
    # AES is served again: the ordinary run gives it the repair window, not 45 days
    p.serve.add("AES")
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-18 19:00"))
    assert p.start_for("AES") == D("2026-02-09")
    assert stocks_requiring_repair(con) == set()
    aes = _px(con, "AES")
    assert aes[MONDAY] == pytest.approx(TRUE[MONDAY])            # the old legacy row fixed
    np.testing.assert_allclose(aes[aes.index > D("2026-02-11")].pct_change().dropna(),
                               TRUE[aes.index[aes.index > D("2026-02-11")]].pct_change().dropna(),
                               atol=1e-12)
    # and from then on it is routine
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-21 19:00"))
    assert p.start_for("AES") > D("2026-10-01")


def test_a_targeted_repair_returns_only_its_stock_to_normal(monkeypatch):
    con = _legacy()
    p = Provider(monkeypatch, ["AAA", "AES", "BBB"], serve={"AAA", "BBB"})
    _repair(con)
    p.serve.add("AES")
    _repair(con, stocks=["AES"])
    assert _repaired(con) == {"AAA", "AES", "BBB"}
    assert len(_marker(con)) == 1                                # no second run record


def test_a_targeted_repair_never_marks_other_stocks(monkeypatch):
    con = _legacy()
    Provider(monkeypatch, ["AAA", "AES", "BBB"])
    _repair(con, stocks=["AAA"])
    assert _repaired(con) == {"AAA"}
    assert stocks_requiring_repair(con) == {"AES", "BBB"}
    assert _marker(con) == []
    with pytest.raises(FP.PriceRepairRequired):                  # still the legacy DB
        FP.incremental_ingest_all_prices_yf(con, now=LATER)


def test_an_inactive_legacy_stock_that_becomes_active_is_repaired_first(monkeypatch):
    con = _legacy(("AAA", "AES", "BBB", "ZZZ"))
    p = Provider(monkeypatch, ["AAA", "AES", "BBB"])             # ZZZ inactive at repair
    _repair(con)
    assert stocks_requiring_repair(con) == {"ZZZ"}
    p.active.append("ZZZ"); p.serve.add("ZZZ")                   # rejoins the index
    FP.incremental_ingest_all_prices_yf(con, now=LATER)
    assert p.start_for("ZZZ") == D("2026-02-09")
    assert stocks_requiring_repair(con) == set()
    assert _px(con, "ZZZ")[MONDAY] == pytest.approx(TRUE[MONDAY])


def test_a_new_stock_with_a_clean_full_history_is_not_legacy(monkeypatch):
    con = _legacy()
    p = Provider(monkeypatch, ["AAA", "AES", "BBB"])
    _repair(con)
    AV["NEW"] = _av(9)
    p.active.append("NEW"); p.serve.add("NEW")
    monkeypatch.setattr(FP, "STOCKS_START_DATE", "2025-11-01")
    FP.incremental_ingest_all_prices_yf(con, now=LATER)
    assert p.start_for("NEW") == D("2025-11-01")                 # its full first load
    assert "NEW" in _repaired(con) and stocks_requiring_repair(con) == set()
    FP.incremental_ingest_all_prices_yf(con, now=ny("2026-12-18 19:00"))
    assert p.start_for("NEW") > D("2026-10-01")                  # then routine


# ── 3. Interruption, repetition, existing safeguards ───────────────────────────

def test_an_interrupted_repair_is_completed_by_a_retry(monkeypatch):
    con = _legacy()
    Provider(monkeypatch, ["AAA", "AES", "BBB"], interrupt="BBB")
    with pytest.raises(KeyboardInterrupt):
        _repair(con)
    assert _repaired(con) == {"AAA", "AES"}                       # recorded as each finished
    assert _marker(con) == []                                    # the run did not complete
    Provider(monkeypatch, ["AAA", "AES", "BBB"])
    _repair(con)
    assert stocks_requiring_repair(con) == set() and _marker(con) == [(3, "")]
    clean = _legacy()
    _repair(clean)
    for s in ("AAA", "AES", "BBB"):
        pd.testing.assert_series_equal(_px(con, s), _px(clean, s))


def test_a_repeated_repair_is_idempotent(monkeypatch):
    con = _legacy()
    Provider(monkeypatch, ["AAA", "AES", "BBB"])
    _repair(con)
    once = {s: _px(con, s) for s in ("AAA", "AES", "BBB")}
    res = _repair(con)
    assert all(r["factor"] == 1.0 for r in res)
    for s, px in once.items():
        pd.testing.assert_series_equal(px, _px(con, s))
    assert con.execute(f"SELECT COUNT(*) FROM {REPAIRED_STOCKS_TABLE}").fetchone()[0] == 3


def test_a_returning_stock_whose_basis_cannot_be_established_still_blocks(monkeypatch):
    """The repair window for a returning stock goes through the evidence rule: if its
    Feb 9-11 rows disagree with the provider, it is an integrity failure (stage 2 refuses),
    not a quiet routine reconciliation."""
    con = _legacy()
    p = Provider(monkeypatch, ["AAA", "AES", "BBB"], serve={"AAA", "BBB"})
    _repair(con)
    AV["AES"] = AV["AES"].copy(); AV["AES"].iloc[-2] *= 1.01     # Yahoo's Feb 10 differs
    try:
        p.serve.add("AES")
        FP.incremental_ingest_all_prices_yf(con, now=LATER)
    finally:
        AV["AES"] = _av(1)
    assert _issues(con) == [("AES", D("2026-02-09").date())]
    assert stocks_requiring_repair(con) == {"AES"}
    with pytest.raises(Exception, match="unestablished price basis"):
        assert_no_open_price_issues(con)


# ── 4. Scoring: an unrepaired stock never gets a scored call ───────────────────

GRID = pd.bdate_range("2023-01-02", "2026-12-31")


def _events():
    """Three stocks, 15 quarterly AMC events each (2023-01 .. 2026-07) with every horizon
    available, plus a pending event in 2027."""
    rows = []
    for s, base in (("AAA", 0.09), ("BBB", 0.09), ("ZZZ", 0.09)):
        for q in range(15):
            d = GRID[GRID.get_loc(D("2023-01-10")) + 63 * q]
            row = {"stock": s, "earnings_date": d, "is_pending": False, "announce_window": "AMC",
                   "anchor_date": d, "abs_reaction_3d_anchored": base + 0.001 * q}
            for k in (1, 3, 5):
                row[f"reaction_{k}d_anchored"] = base + 0.001 * q
                row[f"reaction_{k}d_anchored_status"] = "available"
            rows.append(row)
        rows.append({"stock": s, "earnings_date": D("2027-01-26"), "is_pending": True,
                     "announce_window": "UNKNOWN", "anchor_date": pd.NaT,
                     "abs_reaction_3d_anchored": np.nan,
                     **{f"reaction_{k}d_anchored": np.nan for k in (1, 3, 5)},
                     **{f"reaction_{k}d_anchored_status": "pending" for k in (1, 3, 5)}})
    return pd.DataFrame(rows).sort_values(["stock", "earnings_date"]).reset_index(drop=True)


def _daily():
    return pd.DataFrame({"stock": "AAA", "date": GRID})


def _scored(unrepaired, active=("AAA", "BBB")):
    ev = withhold_unrepaired_outcomes(_events(), _daily(), unrepaired, set(active))
    return B.score_events(ev, _daily())


def _pending(ev, s):
    return ev[(ev["stock"] == s) & ev["is_pending"]].iloc[0]


def test_unrepaired_prices_cannot_produce_a_scored_call():
    ok = _scored(set())
    assert _pending(ok, "AAA")["risk_tier"] != B.UNSCORED            # it WOULD be scored
    ev = _scored({"AAA"})
    p = _pending(ev, "AAA")
    assert p["risk_tier"] == B.UNSCORED and np.isnan(p["risk_score"])
    assert p["model_b_n_prior"] == 0
    pd.testing.assert_series_equal(_pending(ev, "BBB")[["risk_tier", "risk_score"]],
                                   _pending(ok, "BBB")[["risk_tier", "risk_score"]])


def test_the_affected_upcoming_event_is_explicit_not_dropped_or_normal():
    ev = _scored({"AAA"})
    aaa = ev[ev["stock"] == "AAA"]
    assert aaa["is_pending"].sum() == 1                              # still there
    assert (aaa["price_repair_status"] == "unrepaired").all()
    assert (aaa.loc[~aaa["is_pending"], "reaction_3d_anchored_status"] == UNREPAIRED_STATUS).all()
    assert aaa.loc[~aaa["is_pending"], "abs_reaction_3d_anchored"].isna().all()
    assert _pending(ev, "AAA")["risk_tier"] == "Unscored"
    assert (ev.loc[ev["stock"] == "BBB", "price_repair_status"] == "repaired").all()


def test_an_inactive_unrepaired_stock_keeps_only_its_alpha_vantage_outcomes():
    ev = withhold_unrepaired_outcomes(_events(), _daily(), {"ZZZ"}, {"AAA", "BBB"})
    z = ev[(ev["stock"] == "ZZZ") & ~ev["is_pending"]]
    early = z["earnings_date"] <= D("2026-02-01")
    assert (z.loc[early, "reaction_3d_anchored_status"] == "available").all()
    assert (z.loc[~early, "reaction_3d_anchored_status"] == UNREPAIRED_STATUS).all()
    assert z.loc[~early, "abs_reaction_3d_anchored"].isna().all()


def test_a_horizon_reaching_past_the_legacy_boundary_is_withheld():
    """An event anchored on 2026-02-06 (Fri): its 1- and 3-session endpoints are Feb 9 and
    Feb 11 (Alpha Vantage), its 5-session endpoint Feb 13 (legacy yfinance)."""
    ev = _events()
    i = ev.index[(ev["stock"] == "ZZZ") & ~ev["is_pending"]][-1]
    ev.loc[i, ["earnings_date", "anchor_date"]] = D("2026-02-06")
    out = withhold_unrepaired_outcomes(ev, _daily(), {"ZZZ"}, {"AAA", "BBB"})
    assert out.loc[i, "reaction_1d_anchored_status"] == "available"
    assert out.loc[i, "reaction_3d_anchored_status"] == "available"
    assert out.loc[i, "reaction_5d_anchored_status"] == UNREPAIRED_STATUS


def test_the_production_frame_supplies_the_unrepaired_stocks():
    import ast
    tree = ast.parse(open("pipeline/events.py").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "build_pipeline_event_frame")
    call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                and getattr(n.func, "id", None) == "build_event_frame")
    kw = {k.arg: k.value for k in call.keywords}
    assert getattr(kw["unrepaired_stocks"].func, "id", None) == "load_pipeline_unrepaired_stocks"
