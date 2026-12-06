# ingestion/fetch_prices.py
import os
import time
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, date, timedelta
from utilities.db_utilities import (PRICE_ISSUES_TABLE, REPAIRED_STOCKS_TABLE, LEGACY_LAST_AV_SESSION,
                                    stocks_requiring_repair,
                                    stock_already_in_prices_db, get_max_dates_by_stock,
                                    create_prices_table_if_not_exists)
from utilities.api_functions import (fetch_daily_adjusted_prices)
from utilities.data_utilities import get_alpha_vantage_api_key, read_stocks_to_fetch
from utilities.output_utilities import get_run_logs_dir
from utilities.time_utilities import last_completed_session, nyse_sessions
from config import (
    STOCKS_START_DATE,
    ALPHAVANTAGE_CALLS_PER_MINUTE)

logger = logging.getLogger(__name__)

def ingest_all_stocks(con):
    """
        This function updates the 'prices' table in the duckDB.
    """
    already, inserted, failed = 0,0,0
    FAILED_LOG_PATH = os.path.join(get_run_logs_dir(), "debug_failed_price_ingestion.txt")
    API_KEY = get_alpha_vantage_api_key()
    min_sleep = 60.0 / float(ALPHAVANTAGE_CALLS_PER_MINUTE)
    stocks = read_stocks_to_fetch()
    if not stocks:
        raise ValueError("No stocks found.")
    cutoff = pd.to_datetime(STOCKS_START_DATE).date()

    if not API_KEY:
        raise RuntimeError("Set ALPHAVANTAGE_API_KEY env var first.")
    # reset failure log each run (simple)
    with open(FAILED_LOG_PATH, "w", encoding="utf-8") as f:
        f.write("stock\terror\n")

    global_max_date = con.execute("SELECT MAX(date) FROM prices").fetchone()[0] # type: ignore
    max_date_by_stock = get_max_dates_by_stock(con, "prices", "date")
    print(f"Stocks: {len(stocks)}")
    print("Prices DB global max date:", global_max_date)

    for i, stock in enumerate(stocks, start=1):
        stock_max_date = max_date_by_stock.get(stock)
        print(f"\n{stock} Max date is {stock_max_date}")
        try:
            outputsize="full"
            if stock_already_in_prices_db(con, stock):
                if i % 50 == 0:
                    print(f"[{i}/{len(stocks)}] already in DB: {already}, inserted: {inserted}, failed: {failed}")
                # TODO: 18/2/26 implement "stale-ticker" detection rule
                # def trading_days_since(last_date, calendar="NYSE"):
                #     cal = mcal.get_calendar(calendar)
                #     schedule = cal.schedule(start_date=last_date, end_date=date.today())
                #     return len(schedule)
                # if trading_days_since(global_max_date) > 5: # >10 trading days
                #     with open(FAILED_LOG_PATH, "a", encoding="utf-8") as f:
                #         f.write(f"{stock}\t{"Appears to be delisted, (last price: {stock_max_date})"}\n")
                #     # You could log something like:
                #     # DAY appears delisted (last price: 2026-02-03)
                #     # stock = "inactive" # mark ticker as inactive
                #     continue # skip ingestion attempts
                if (stock_max_date is not None) and (global_max_date is not None) and (stock_max_date >= global_max_date):
                    already += 1
                    print(f"{stock} is up to date")
                    continue
                else:
                    outputsize = "compact"

            print(f"[{i}/{len(stocks)}] Fetching {stock} ...")
            data = fetch_daily_adjusted_prices(stock, outputsize)
            # Basic failure handling (AlphaVantage often returns errors inside JSON)
            if "Error Message" in data:
                print(f"[{i}] {stock}: no data / error")
                time.sleep(min_sleep)
                continue

            ts = data["Time Series (Daily)"]

            rows = []
            for date_str, ohlc in ts.items():
                price = float(ohlc["5. adjusted close"])
                rows.append((stock, date_str, price))

            df = pd.DataFrame(rows, columns=["stock", "date", "price"])
            df["date"] = pd.to_datetime(df["date"]).dt.date
            if stock_max_date is not None:
                df = df[df["date"] > stock_max_date]   # only new days for that stock
            else:
                df = df[df["date"] >= cutoff]     # full ingest case
            if df.empty:
                # nothing new; update counters and move on
                already += 1
                time.sleep(min_sleep)
                continue

            df["ingested_at"] = datetime.now()

            con.register("tmp_prices", df)
            before = con.execute("SELECT COUNT(*) FROM prices WHERE stock = ?", [stock]).fetchone()[0] # type: ignore
            con.execute("INSERT OR IGNORE INTO prices SELECT * FROM tmp_prices;")
            con.unregister("tmp_prices")
            after  = con.execute("SELECT COUNT(*) FROM prices WHERE stock = ?", [stock]).fetchone()[0] # type: ignore
            added = after - before
            min_date, max_date = con.execute(
                "SELECT MIN(date), MAX(date) FROM prices WHERE stock = ?;",
                [stock]
            ).fetchone() # type: ignore
            print(f"Added {added} rows ({min_date} -> {max_date})")
            if added > 0:
                inserted += 1
            print(f"Inserted {after} rows ({min_date} -> {max_date})")
            # update cached max so later logic in same run is consistent
            max_date_by_stock[stock] = max_date
        except Exception as e:
            failed += 1
            err = f"{type(e).__name__}: {e}"
            print(f" FAILED {stock}: {err}")
            # ensure tmp view not left behind
            try:
                con.unregister("tmp_prices")
            except Exception:
                pass
            with open(FAILED_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(f"{stock}\t{err}\n")
        # always sleep a bit to respect rate limits
        time.sleep(min_sleep)
    
    print("\nIngesting Prices Done.")
    print("skipped/up-to-date:", already)
    print("inserted new:", inserted)
    print("failed:", failed)
    print("failures saved to:", FAILED_LOG_PATH)
    return

BATCH_SIZE = 100

# ── yfinance ingestion: reconcile a recent window, never just append ────────────────────
# Adjusted closes are a moving target: a split, spin-off or dividend makes the provider
# re-adjust the stock's whole history. The previous design fetched only dates after the
# DB's GLOBAL max date and appended them, which (audit H4) left every older row on the
# old basis — MNST's 2:1 split of 2026-08-11 read as a -51.7% earnings reaction — and,
# because the start was global, one stock ingested ahead of the rest left a hole in all
# the others (2026-05-19..21, 497 of 500 stocks).
#
# Now every run re-fetches, per stock, a window that reaches back past its last stored
# row, and reconciles it (`reconcile_stock_prices`): rows in the window are replaced by
# the provider's (consistent) values, missing sessions in the window are filled, and if
# the provider's basis moved, every older row is rescaled by one factor onto the new
# basis — returns inside the old history are unchanged, the seam disappears. Every
# rescale is logged in `price_basis_log`. Run with `since=` to repair a longer stretch
# once (the 2026 history: since="2026-02-11", the last Alpha Vantage full-load session).
#
# Only COMPLETED sessions are stored (2026-12-03). Requesting daily bars "through today"
# while the market is open returns today's candle with the latest intraday trade as its
# close; the Monday-afternoon runs stored those as closes on 2026-10-26, 11-16 and 11-23.
# Now the request ends at the last session whose scheduled close + PRICE_CLOSE_SETTLE_HOURS
# has passed (utilities.time_utilities.last_completed_session: NYSE calendar — holidays,
# early closes, DST — compared as absolute instants, so the host timezone plays no part),
# and whatever the provider returns is validated again before it is written or used for
# the basis factor (`validate_fresh_closes`): nothing after that session, nothing on a
# date that was not an NYSE session, no missing / non-positive / conflicting prices.
# The `since=` repair path goes through the same function and the same rules.
#
# The factor must be ESTABLISHED, not taken from one row (2026-12-03). Two consistent
# series differ by one constant ratio, so the first BASIS_EVIDENCE_SESSIONS common sessions
# must agree on it within BASIS_EVIDENCE_TOL. If they do not, a stored row at the seam is
# wrong (a mid-session close, a revised price) or the stored series changes basis right
# there, and no single factor can be trusted: the stock is left UNCHANGED, the problem is
# recorded in `price_integrity_issues` (stage 2 refuses to build anything while one is
# open: it cannot reach a published call), and only a reconciliation whose window starts
# on or before the refused one clears it — the extended repair (`since=` earlier, for that
# stock: `stocks=[...]`). Measured on the 2026-12-03 data (audit file §9): two downloads of
# one basis agree within 1e-7; Alpha Vantage rows vs Yahoo differ by up to 2.9e-4 across
# dividend dates (the accepted AV/yfinance disagreement); a mid-session first row deviates
# by up to 4.3% (median 0.4%). A deviation inside the tolerance moves the seam return by
# less than 0.05% and is logged when it exceeds the noise; a larger one is refused.
RECONCILE_LOOKBACK_DAYS = 45      # calendar days re-fetched every run
RECONCILE_OVERLAP_DAYS = 14       # and at least this far before the stock's last stored row
BASIS_REL_TOL = 1e-6              # float noise between two downloads of the same basis
BASIS_EVIDENCE_SESSIONS = 3       # common sessions that must agree on the factor
BASIS_EVIDENCE_TOL = 5e-4         # max relative spread of their ratios (materiality bound)
BASIS_NOISE_TOL = 1e-5            # spreads above this are logged even when accepted

# The one-time repair of the legacy production DB (Alpha Vantage history through
# LEGACY_LAST_AV_SESSION, then the old append-only yfinance code, with mid-session closes
# on 2026-10-26, 11-16 and 11-23). REQUIRED_REPAIR_SINCE leaves BASIS_EVIDENCE_SESSIONS
# Alpha Vantage sessions (Feb 9, 10, 11) to establish each factor: from Feb 11 the second
# and third common rows are the old yfinance appends, on another basis for 26 stocks.
#
# Two records, two meanings (2026-12-06):
#   * per stock, `price_repaired_stocks` (utilities.db_utilities.REPAIRED_STOCKS_TABLE):
#     a reconciliation whose window started on or before REQUIRED_REPAIR_SINCE — or a full
#     first load of a stock with no stored rows — SUCCEEDED for it. Written in the same
#     transaction as its prices. Until then the stock's stored history is unverified: the
#     event frame withholds its outcomes and its call is Unscored (pipeline/events), and
#     every ingestion run, ordinary or not, gives it the repair window again — a stock
#     Yahoo did not serve (AES), a failed batch, an interrupted run, an inactive stock that
#     becomes active again. It never returns to the short routine window unrepaired.
#   * database-wide, `price_repairs`: the full repair RUN (all active stocks, since <=
#     REQUIRED_REPAIR_SINCE) happened, with its reconciled count and the stocks it could
#     not reconcile. It only unlocks ordinary ingestion on the legacy DB, so the first
#     repair goes through the backup-and-verify procedure instead of happening in place.
#     It says nothing about any one stock.
REQUIRED_REPAIR_SINCE = pd.Timestamp("2026-02-09")
REPAIR_NAME = "completed_sessions_repair"


class PriceBasisError(RuntimeError):
    """The fetched window shares no date with the stored history: the basis is unknowable."""


class UnverifiedBasisError(PriceBasisError):
    """The overlap does not establish one factor for the history before the window."""


class PriceRepairRequired(RuntimeError):
    """Ordinary ingestion on the legacy DB before the one-time repair."""


def basis_evidence(stored: pd.DataFrame, fresh: pd.DataFrame,
                   sessions: int = BASIS_EVIDENCE_SESSIONS) -> pd.DataFrame:
    """The first `sessions` dates both hold, with fresh/stored ratios [date, ratio]."""
    common = stored.merge(fresh.dropna(subset=["price"]), on="date",
                          suffixes=("_stored", "_fresh")).sort_values("date")
    common["ratio"] = common["price_fresh"] / common["price_stored"]
    return common[["date", "ratio"]].head(sessions).reset_index(drop=True)


def evidence_spread(ev: pd.DataFrame) -> float:
    return float(ev["ratio"].max() / ev["ratio"].min() - 1.0)


def reconcile_stock_prices(stored: pd.DataFrame, fresh: pd.DataFrame,
                           rel_tol: float = BASIS_REL_TOL,
                           sessions: int = BASIS_EVIDENCE_SESSIONS,
                           tol: float = BASIS_EVIDENCE_TOL) -> tuple[pd.DataFrame, float]:
    """Pure reconciliation of ONE stock. `stored`: its rows already in the DB [date, price];
    `fresh`: the provider's adjusted closes for a window [date, price] (consistent among
    themselves by construction — one download).

    Returns (window_rows, factor): `window_rows` replace every stored row on those dates
    and fill sessions the DB lacks; every OTHER stored row is multiplied by `factor`
    (1.0 when the basis did not move). The factor is fresh/stored on the earliest date
    both hold — the row that shares the basis of everything stored before the window —
    and only if the first `sessions` common dates agree on it within `tol`; otherwise
    UnverifiedBasisError (see the block comment above). Not a median: a stored basis change
    or a bad row LATER in the window is irrelevant (those rows are replaced), and one at
    the seam must refuse, not be outvoted.
    """
    fresh = fresh.dropna(subset=["price"])
    if stored.empty:
        return fresh[["date", "price"]].copy(), 1.0
    ev = basis_evidence(stored, fresh, sessions)
    if ev.empty:
        raise PriceBasisError("fetched window does not overlap the stored history")
    if len(ev) < sessions:
        raise UnverifiedBasisError(
            f"only {len(ev)} common session(s) with the stored history; {sessions} must "
            "agree before older rows are rescaled")
    spread = evidence_spread(ev)
    if not spread <= tol:
        detail = ", ".join(f"{d.date()} x{r:.6f}" for d, r in zip(ev["date"], ev["ratio"]))
        raise UnverifiedBasisError(
            f"the first {sessions} common sessions disagree on the basis factor by "
            f"{spread:.2e} (> {tol:.0e}): {detail} — a stored row at the seam is wrong or "
            "the stored history changes basis there; older rows left unchanged")
    factor = float(ev["ratio"].iloc[0])
    if abs(factor - 1.0) <= rel_tol:
        factor = 1.0
    return fresh[["date", "price"]].copy(), factor


def _ensure_basis_log(con):
    con.execute("""CREATE TABLE IF NOT EXISTS price_basis_log (
        stock TEXT, applied_at TIMESTAMP, factor DOUBLE, rows_rescaled BIGINT,
        window_start DATE, window_rows BIGINT)""")
    con.execute(f"""CREATE TABLE IF NOT EXISTS {PRICE_ISSUES_TABLE} (
        stock TEXT, detected_at TIMESTAMP, window_start DATE, detail TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS price_repairs (
        name TEXT, applied_at TIMESTAMP, since DATE, through DATE,
        reconciled BIGINT, not_reconciled TEXT)""")
    con.execute(f"""CREATE TABLE IF NOT EXISTS {REPAIRED_STOCKS_TABLE} (
        stock TEXT, repaired_at TIMESTAMP, window_start DATE, through DATE)""")


def require_legacy_repair(con) -> None:
    """Refuse ordinary ingestion on the legacy DB before the one-time repair: one holding
    rows on both sides of LEGACY_LAST_AV_SESSION (Alpha Vantage history + old yfinance
    appends) with no `price_repairs` marker. A DB built by this code (no legacy rows, or
    every window starting at the beginning) is not legacy."""
    has_marker = con.execute("SELECT COUNT(*) FROM price_repairs WHERE name = ? AND since <= ?",
                             [REPAIR_NAME, REQUIRED_REPAIR_SINCE.date()]).fetchone()[0]
    if has_marker:
        return
    before, after = con.execute(
        "SELECT COUNT(*) FILTER (WHERE date <= ?), COUNT(*) FILTER (WHERE date > ?) FROM prices",
        [LEGACY_LAST_AV_SESSION.date(), LEGACY_LAST_AV_SESSION.date()]).fetchone()
    if before and after:
        raise PriceRepairRequired(
            "REFUSING ORDINARY PRICE INGESTION: this is the legacy price DB (Alpha Vantage "
            f"history to {LEGACY_LAST_AV_SESSION.date()} plus old yfinance appends, which "
            "stored mid-session closes) and the one-time repair has not run on it. Run it "
            "first (on a copy, verified, then swapped in — CLAUDE.md, Price and Event "
            "Integrity):\n"
            "  incremental_ingest_all_prices_yf(con, since=\""
            f"{REQUIRED_REPAIR_SINCE.date()}\")")


def apply_reconciliation(con, stock: str, window_rows: pd.DataFrame, factor: float,
                         now: datetime, repaired: tuple | None = None) -> dict:
    """Write one stock's reconciliation in a single transaction. `repaired` =
    (window_start, through) records, in that same transaction, that this reconciliation
    completed the stock's one-time repair."""
    w = window_rows.copy()
    w["date"] = pd.to_datetime(w["date"]).dt.date
    w.insert(0, "stock", stock)
    w["ingested_at"] = now
    con.execute("BEGIN")
    try:
        con.register("tmp_window", w[["stock", "date", "price", "ingested_at"]])
        rescaled = 0
        if factor != 1.0:
            rescaled = con.execute(
                "SELECT COUNT(*) FROM prices WHERE stock = ? AND date NOT IN (SELECT date FROM tmp_window)",
                [stock]).fetchone()[0]
            con.execute("UPDATE prices SET price = price * ? WHERE stock = ? "
                        "AND date NOT IN (SELECT date FROM tmp_window)", [factor, stock])
        con.execute("DELETE FROM prices WHERE stock = ? AND date IN (SELECT date FROM tmp_window)",
                    [stock])
        con.execute("INSERT INTO prices SELECT * FROM tmp_window")
        if factor != 1.0:
            con.execute("INSERT INTO price_basis_log VALUES (?, ?, ?, ?, ?, ?)",
                        [stock, now, factor, rescaled, w["date"].min(), len(w)])
        if repaired is not None:
            con.execute(f"DELETE FROM {REPAIRED_STOCKS_TABLE} WHERE stock = ?", [stock])
            con.execute(f"INSERT INTO {REPAIRED_STOCKS_TABLE} VALUES (?, ?, ?, ?)",
                        [stock, now, repaired[0], repaired[1]])
        con.unregister("tmp_window")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"stock": stock, "factor": factor, "rescaled": rescaled, "window_rows": len(w)}


def validate_fresh_closes(fresh: pd.DataFrame, through) -> tuple[pd.DataFrame, dict]:
    """Keep only provider rows that are completed NYSE sessions on or before `through`
    (the last completed session), with one positive, finite price per stock and date.
    Returns (kept, dropped counts by reason). Applied before reconciliation, so a bad row
    can neither be stored nor set a stock's basis factor."""
    dropped = {}
    f = fresh.copy()
    f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    through = pd.Timestamp(through)

    def drop(mask, reason):
        nonlocal f
        n = int(mask.sum())
        if n:
            dropped[reason] = dropped.get(reason, 0) + n
            f = f[~mask]

    drop(f["date"] > through, "after_last_completed_session")
    if not f.empty:
        sessions = set(pd.to_datetime(nyse_sessions(f["date"].min().date(), through.date())))
        drop(~f["date"].isin(sessions), "not_an_nyse_session")
    price = pd.to_numeric(f["price"], errors="coerce")
    drop(~(price.notna() & np.isfinite(price) & (price > 0)).to_numpy(), "missing_or_non_positive_price")
    f = f.drop_duplicates(["stock", "date", "price"])
    drop(f.duplicated(["stock", "date"], keep=False), "conflicting_duplicate")
    return f, dropped


def _download_closes(tickers, start, end) -> pd.DataFrame:
    """Long frame [stock, date, price] of adjusted closes. Isolated so tests stub it."""
    raw = yf.download(tickers, start=str(start), end=str(end), auto_adjust=True,
                      progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["stock", "date", "price"])
    closes = raw["Close"] if "Close" in raw.columns else raw
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=tickers[0])
    out = closes.stack().rename("price").reset_index()
    out.columns = ["date", "stock", "price"]
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    return out[["stock", "date", "price"]]


def incremental_ingest_all_prices_yf(con, since=None, today=None, now=None, stocks=None):
    """Reconciling price update via yfinance (no API key). See the block comment above.

    `now` (tz-aware instant, default the real clock) decides the last completed session;
    `today` (optional, for reproducible repairs) caps it further: nothing after that date
    is fetched or stored even if it has completed. `stocks` restricts the run to those
    active tickers (a targeted extended repair, with `since=`).

    Without `since=` on or before REQUIRED_REPAIR_SINCE, refuses the legacy DB until the
    one-time repair has run (`require_legacy_repair`). A stock whose overlap does not
    establish its basis factor is left unchanged and recorded in price_integrity_issues."""
    targeted = stocks is not None
    active = read_stocks_to_fetch(con, active_only=True)
    stocks = [s for s in active if s in set(stocks)] if targeted else active
    if not stocks:
        raise ValueError("No stocks found.")
    create_prices_table_if_not_exists(con)
    _ensure_basis_log(con)
    repairing = since is not None and pd.Timestamp(since) <= REQUIRED_REPAIR_SINCE
    if not repairing:
        require_legacy_repair(con)
    needs_repair = stocks_requiring_repair(con)
    through = pd.Timestamp(last_completed_session(now))
    if today is not None:
        through = min(through, pd.Timestamp(today).normalize())
    end = (through + pd.Timedelta(days=1)).date()         # yfinance's end is exclusive
    logger.info(f"Prices: fetching completed sessions through {through.date()} "
                f"(request end {end}, exclusive)")
    today = through                                       # the lookback counts from here
    last = get_max_dates_by_stock(con, "prices", "date")
    now = datetime.now()

    def window_start(stock):
        if since is not None:
            return pd.Timestamp(since)
        s_last = last.get(stock)
        if s_last is None:
            return pd.Timestamp(STOCKS_START_DATE)
        routine = min(today - pd.Timedelta(days=RECONCILE_LOOKBACK_DAYS),
                      pd.Timestamp(s_last) - pd.Timedelta(days=RECONCILE_OVERLAP_DAYS))
        if stock in needs_repair:                  # never back to routine unrepaired
            return min(routine, REQUIRED_REPAIR_SINCE)
        return routine

    pending_repair = sorted(set(stocks) & needs_repair)
    if pending_repair and not repairing:
        logger.warning(f"Prices: {len(pending_repair)} stock(s) still need the one-time repair "
                       f"and get the window from {REQUIRED_REPAIR_SINCE.date()}: "
                       f"{', '.join(pending_repair)}")

    results, failed, rejected, unverified = [], [], {}, []
    for batch_start in range(0, len(stocks), BATCH_SIZE):
        batch = stocks[batch_start: batch_start + BATCH_SIZE]
        starts = {s: window_start(s) for s in batch}
        try:
            fresh_all = _download_closes(batch, min(starts.values()).date(), end)
        except Exception as e:
            logger.warning(f"Batch [{batch_start+1}–{batch_start+len(batch)}] failed: {e}")
            failed += batch
            continue
        fresh_all, dropped = validate_fresh_closes(fresh_all, through)
        for reason, n in dropped.items():
            rejected[reason] = rejected.get(reason, 0) + n
        for stock in batch:
            fresh = fresh_all[(fresh_all["stock"] == stock) & (fresh_all["date"] >= starts[stock])]
            if fresh.empty:
                failed.append(stock)
                continue
            stored = con.execute("SELECT date, price FROM prices WHERE stock = ?", [stock]).df()
            stored["date"] = pd.to_datetime(stored["date"])
            try:
                rows, factor = reconcile_stock_prices(stored, fresh[["date", "price"]])
            except UnverifiedBasisError as e:
                logger.error(f"{stock}: {e}")
                con.execute(f"DELETE FROM {PRICE_ISSUES_TABLE} WHERE stock = ?", [stock])
                con.execute(f"INSERT INTO {PRICE_ISSUES_TABLE} VALUES (?, ?, ?, ?)",
                            [stock, now, starts[stock].date(), str(e)])
                unverified.append(stock)
                continue
            except PriceBasisError as e:
                logger.warning(f"{stock}: {e} — left unchanged")
                failed.append(stock)
                continue
            if not stored.empty:
                spread = evidence_spread(basis_evidence(stored, fresh[["date", "price"]]))
                if spread > BASIS_NOISE_TOL:
                    logger.warning(f"{stock}: basis factor accepted; its {BASIS_EVIDENCE_SESSIONS} "
                                   f"evidence sessions agree within {spread:.1e} "
                                   f"(tolerance {BASIS_EVIDENCE_TOL:.0e})")
            repaired = None
            if stored.empty or starts[stock] <= REQUIRED_REPAIR_SINCE:
                repaired = (starts[stock].date(), through.date())
            results.append(apply_reconciliation(con, stock, rows, factor, now, repaired))
            # A recorded problem is cleared only by a window reaching back as far as the
            # one that was refused (the extended repair), never by a shorter routine one.
            con.execute(f"DELETE FROM {PRICE_ISSUES_TABLE} WHERE stock = ? AND window_start >= ?",
                        [stock, starts[stock].date()])
    if results and not targeted and all(
            window_start(r["stock"]) <= REQUIRED_REPAIR_SINCE for r in results):
        con.execute("INSERT INTO price_repairs VALUES (?, ?, ?, ?, ?, ?)",
                    [REPAIR_NAME, now, min(window_start(r["stock"]) for r in results).date(),
                     through.date(), len(results), ", ".join(sorted(set(failed + unverified)))])
    moved = [r for r in results if r["factor"] != 1.0]
    logger.info(f"Prices reconciled (yfinance): {len(results)} stocks, "
                f"{sum(r['window_rows'] for r in results)} window rows, "
                f"{len(moved)} basis changes, {len(failed)} failed")
    for r in moved:
        logger.info(f"  basis change {r['stock']}: x{r['factor']:.6f} on {r['rescaled']} older rows")
    if failed:
        logger.warning(f"  not reconciled: {', '.join(sorted(set(failed)))}")
    if rejected:
        logger.warning(f"  provider rows rejected before writing: {rejected}")
    if unverified:
        logger.error(f"  basis NOT established, left unchanged: {', '.join(sorted(unverified))}")
    still = sorted(set(stocks) & stocks_requiring_repair(con))
    if still:
        logger.warning(f"  still WITHOUT the one-time repair (outcomes withheld, calls "
                       f"Unscored until a later run repairs them): {', '.join(still)}")
    open_issues = con.execute(f"SELECT stock, window_start FROM {PRICE_ISSUES_TABLE} "
                              "ORDER BY stock").fetchall()
    if open_issues:
        logger.error(
            f"  PRICE INTEGRITY: {len(open_issues)} stock(s) with an unestablished basis — "
            "nothing downstream runs until each is repaired with a window reaching back "
            "before the problem: incremental_ingest_all_prices_yf(con, since=<earlier "
            f"session>, stocks=[...]). Open: {open_issues}")
    return results
