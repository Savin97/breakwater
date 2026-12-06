# utilities/db_utilities.py
"""
    Function definitions:
    create_prices_table_if_not_exists
    create_earnings_table_if_not_exists
    create_sectors_data_table_if_not_exists
    create_iv_table_if_not_exists
    create_eps_estimates_table_if_not_exists
    create_predictions_table_if_not_exists
    track_record_select / read_track_record
"""
import duckdb
import pandas as pd
import logging
from config import TRACK_RECORD_MODEL_VERSIONS
from datetime import date, timedelta

logger = logging.getLogger(__name__)

# Why every legacy 0.3.1 call is void for the 0.4.0 track record (decided 2026-10-13; the
# 2026-08-31 calls keep their own P4.2 reason below). Stored on each row in void_reason.
LEGACY_0_3_1_VOID_REASON = (
    "Legacy 0.3.1 scorer, retired in 0.4.0: its features and 73/79 tier cuts were built on "
    "the report-date reaction target, which mismeasures before-open (BMO) announcements "
    "(audit/PHASE0_AUDIT_REV2.md Q1-Q2), and the cuts were selected on that same history "
    "with no out-of-sample record (Q3). Not a Model B call; void for the 0.4.0 prospective "
    "track record.")
# Added for calls written by master's pre-rebuild writer, the ones without score_asof_date
# (analysis/save_predictions.py at 8fcf3b7: groupby("stock").last()).
LEGACY_STALE_SCORE_NOTE = (
    " Written by the pre-rebuild master writer: score taken from the stock's latest daily "
    "row, i.e. inherited from its previous completed event (Issue 2, audit Q4); no score "
    "cutoff recorded.")

# Stocks whose price basis ingestion could not establish (ingestion/fetch_prices): left
# unchanged, and nothing downstream may be built while one is open.
PRICE_ISSUES_TABLE = "price_integrity_issues"

# The one-time legacy price repair, per stock (ingestion/fetch_prices). Prices stored by
# the legacy code — Alpha Vantage history through LEGACY_LAST_AV_SESSION, then the
# append-only yfinance code (mid-session closes, unadjusted splits) — are UNVERIFIED for
# a stock until a reconciliation whose window starts on or before the repair date (or a
# full first load) has succeeded for it; that success is recorded here, in the same
# transaction as the prices it wrote. The database-wide `price_repairs` row only says
# that the full repair RUN happened (it unlocks ordinary ingestion); it guarantees nothing
# about any one stock.
LEGACY_LAST_AV_SESSION = pd.Timestamp("2026-02-11")
REPAIRED_STOCKS_TABLE = "price_repaired_stocks"


def stocks_requiring_repair(con) -> set[str]:
    """Legacy stocks with no recorded repair: stored rows dated on or before
    LEGACY_LAST_AV_SESSION (every one of the 503 stocks in the production DB has them) and
    no row in REPAIRED_STOCKS_TABLE. A stock whose whole history was loaded by the current
    code is recorded at that load; one stored only after the legacy period is not legacy."""
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if "prices" not in tables:
        return set()
    have = {r[0] for r in con.execute("SELECT DISTINCT stock FROM prices WHERE date <= ?",
                                      [LEGACY_LAST_AV_SESSION.date()]).fetchall()}
    if REPAIRED_STOCKS_TABLE not in tables:
        return have
    done = {r[0] for r in con.execute(f"SELECT stock FROM {REPAIRED_STOCKS_TABLE}").fetchall()}
    return have - done


class PriceIntegrityError(RuntimeError):
    """An open price-integrity problem: stage 2 refuses to build anything on it."""


def assert_no_open_price_issues(con) -> None:
    """Refuse when ingestion recorded a stock whose basis it could not establish. Its
    stored prices may hold a wrong row at the seam, and nothing built on them may reach a
    published call; the extended repair (fetch_prices, `since=` earlier) clears it."""
    exists = con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = ?",
                         [PRICE_ISSUES_TABLE]).fetchone()
    if not exists:
        return
    rows = con.execute(f"SELECT stock, window_start, detail FROM {PRICE_ISSUES_TABLE} "
                       "ORDER BY stock").fetchall()
    if rows:
        listing = "\n".join(f"  {s} (window from {w}): {d}" for s, w, d in rows)
        raise PriceIntegrityError(
            f"REFUSING TO BUILD: {len(rows)} stock(s) have an unestablished price basis "
            f"({PRICE_ISSUES_TABLE}):\n{listing}\nRepair each with a window reaching back "
            "before the problem, e.g. incremental_ingest_all_prices_yf(con, since=<an earlier "
            "session>, stocks=[...]) on a copy of the DB, verify, swap in.")


def create_prices_table_if_not_exists(con):
    # ensure table exists (match your schema)
    con.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            stock TEXT,
            date  DATE,
            price DOUBLE,
            ingested_at TIMESTAMP
        );
    """)
    # uniqueness constraint - only one row per (stock, date) pair, no duplicates allowed
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS prices_stock_date_uq ON prices(stock, date)")

def create_earnings_table_if_not_exists(con):
    con.execute("""
                    CREATE TABLE IF NOT EXISTS earnings (
                    stock TEXT,
                    earnings_date DATE,
                    fiscal_end_date DATE,
                    reported_eps DOUBLE,
                    estimated_eps DOUBLE,
                    surprise_percentage DOUBLE,
                    ingested_at TIMESTAMP
                ); """)
    con.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS earnings_unique
        ON earnings(stock, earnings_date, fiscal_end_date);
    """)
    # Phase 2 (audit/PHASE0_AUDIT_REV2.md Q1) — the observed announcement time, so the
    # BMO/AMC window is a recorded fact rather than something a later analysis infers
    # from price behavior. Naive NY LOCAL time; the column name carries the zone, which
    # keeps it reproducible regardless of the reader's session timezone.
    # announce_ts_source records where the timestamp came from, so provenance survives
    # into the event frame (invariant 8). NULL means "not observed" — never a default,
    # never back-filled from a guess. The AlphaVantage history is date-only and stays
    # NULL forever; those events are simply unresolved.
    con.execute("ALTER TABLE earnings ADD COLUMN IF NOT EXISTS announce_ts_ny TIMESTAMP")
    con.execute("ALTER TABLE earnings ADD COLUMN IF NOT EXISTS announce_ts_source TEXT")
    # WHEN we observed the provider saying that time. Without it a timestamp collected
    # while the event was still upcoming — a SCHEDULE, which the provider may later
    # correct — is indistinguishable from one observed after the event, and a NULL-only
    # backfill rule freezes the schedule into the historical record forever (external
    # review of Phase 2, item 2). observed_at <= announce_ts_ny means the row is still a
    # schedule and may be refreshed; observed_at > announce_ts_ny means the observation
    # post-dates the announcement and is never overwritten.
    #
    # Naive NY LOCAL time, the SAME convention as announce_ts_ny, because the refresh
    # rule compares the two directly — a comparison that would otherwise depend on the
    # timezone of whatever host ran the ingestion. Write it with
    # `utilities.time_utilities.now_ny()`, never `datetime.now()`. This is not the
    # convention of the legacy `ingested_at` column, which is machine-local; see
    # `ingestion.fetch_earnings_dates._REFRESH_ANNOUNCE_TS_SQL` for how that one is
    # widened before it is ever compared against announce_ts_ny.
    con.execute("ALTER TABLE earnings ADD COLUMN IF NOT EXISTS announce_ts_observed_at TIMESTAMP")


def load_announcement_timing(con) -> pd.DataFrame:
    """Observed announcement timestamps, keyed by (stock, earnings_date).

    The event frame's only source of announcement timing. Reads the `earnings` table and
    nothing else — in particular it never reads audit/provider_timestamps.parquet, which
    was a one-time seed loaded into this column by a backfill since deleted, not a
    runtime input.

    `announce_ts_observed_at` rides along as provenance: it says when the provider was
    observed saying that time, which is what separates a still-upcoming SCHEDULE from a
    post-event observation. A DB predating that column reports it as NaT.

    Where a (stock, earnings_date) somehow carries more than one timestamped row, the
    MOST RECENTLY OBSERVED one wins — a later observation supersedes an earlier one, the
    same rule the ingestion refresh applies.

    Returns an empty frame (not an error) on a DB predating the column, so an old
    database degrades to "every event UNKNOWN and unresolved" rather than to a crash.
    """
    out_cols = ["stock", "earnings_date", "announce_ts_ny", "announce_ts_source",
                "announce_ts_observed_at"]
    cols = {row[0] for row in con.execute("DESCRIBE earnings").fetchall()}
    if "announce_ts_ny" not in cols:
        return pd.DataFrame(columns=out_cols)
    observed = ("announce_ts_observed_at" if "announce_ts_observed_at" in cols
                else "CAST(NULL AS TIMESTAMP)")
    out = con.execute(f"""
        SELECT stock, earnings_date, announce_ts_ny, announce_ts_source,
               {observed} AS announce_ts_observed_at
        FROM earnings
        WHERE announce_ts_ny IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY stock, earnings_date
            ORDER BY {observed} DESC NULLS LAST, announce_ts_ny
        ) = 1
        ORDER BY stock, earnings_date
    """).fetch_df()
    out["earnings_date"] = pd.to_datetime(out["earnings_date"])
    out["announce_ts_ny"] = pd.to_datetime(out["announce_ts_ny"])
    out["announce_ts_observed_at"] = pd.to_datetime(out["announce_ts_observed_at"])
    return out[out_cols]


def load_active_stocks(con) -> set[str]:
    """Tickers whose `stock_data.status` is 'active' — the current universe.

    `status` is maintained by ingestion/fetch_sp500_sectors.py, which reconciles every
    ticker against the live S&P 500 list each run: a ticker that left the index, or the
    old symbol of a rename listed in data/ticker_renames.csv, is 'inactive' (the new
    symbol is its own 'active' row). This is the authority for which stocks may receive
    an upcoming call; nothing here infers activity from prices or earnings dates.
    """
    rows = con.execute("SELECT stock FROM stock_data WHERE status = 'active'").fetchall()
    return {r[0] for r in rows}


def create_sectors_data_table_if_not_exists(con):
    con.execute("""
        CREATE TABLE IF NOT EXISTS stock_data (
        stock TEXT PRIMARY KEY,
        company_name TEXT,
        sector TEXT,
        sub_sector TEXT,
        status TEXT DEFAULT 'active',
        reason TEXT,
        ingested_at TIMESTAMP
    ); """)

def create_eps_estimates_table_if_not_exists(con):
    con.execute("""
        CREATE TABLE IF NOT EXISTS eps_estimates (
            stock                   TEXT,
            snapshot_date           DATE,
            earnings_date           DATE,
            eps_avg                 DOUBLE,
            eps_high                DOUBLE,
            eps_low                 DOUBLE,
            eps_num_analysts        INTEGER,
            eps_dispersion          DOUBLE,
            eps_trend_7d            DOUBLE,
            eps_trend_30d           DOUBLE,
            eps_trend_60d           DOUBLE,
            eps_trend_90d           DOUBLE,
            eps_revision_momentum   DOUBLE,
            eps_revisions_up_7d     INTEGER,
            eps_revisions_down_7d   INTEGER,
            eps_revisions_up_30d    INTEGER,
            eps_revisions_down_30d  INTEGER,
            revenue_avg             DOUBLE,
            revenue_high            DOUBLE,
            revenue_low             DOUBLE,
            ingested_at             TIMESTAMP
        )
    """)
    con.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS eps_estimates_uq
        ON eps_estimates(stock, snapshot_date)
    """)

def create_iv_table_if_not_exists(con):
    con.execute("""
        CREATE TABLE IF NOT EXISTS iv_snapshots (
            stock             TEXT,
            snapshot_date     DATE,
            snapshot_hour     INTEGER,
            earnings_date     DATE,
            days_to_earnings  INTEGER,
            current_price     DOUBLE,
            expiry_used       DATE,
            atm_strike        DOUBLE,
            atm_call_iv       DOUBLE,
            atm_put_iv        DOUBLE,
            atm_iv            DOUBLE,
            expected_move_pct DOUBLE,
            ingested_at       TIMESTAMP
        )
    """)
    con.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS iv_snapshots_uq
        ON iv_snapshots(stock, snapshot_date, snapshot_hour)
    """)


def create_predictions_table_if_not_exists(con):
    """The calls we published, one row per stock per earnings event per run day.
    Scoped to one whole Mon-Fri work week (see publishing/archive_calls.py and
    work_week_window) — the same window the digest emails, so this is the product
    record rather than a dump of every scored event. Two week columns, easy to confuse:
      week_start — Monday of the week the COMPANY REPORTS (derived from earnings_date)
      run_week   — Monday of the week WE MADE THE CALL (derived from prediction_asof_date)
    Backtest against predictions_first_call (the view below); use this table directly
    only to study how a call drifted between the first call and the event.
    """
    con.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            prediction_asof_date    DATE,
            run_week                DATE,
            week_start              DATE,
            stock                   TEXT,
            earnings_date           DATE,
            tier                    TEXT,
            risk_score              DOUBLE,
            is_high_conviction      BOOLEAN,
            pre_earnings_drift_flag TEXT,
            surprise_momentum_flag  TEXT,
            model_version           TEXT,
            git_commit              TEXT,
            score_asof_date         DATE,
            ingested_at             TIMESTAMP
        );
    """)
    # Self-migration for DBs created before run_week existed. Needed because
    # scripts/sync_pipeline.sh overwrites the local DB with the droplet's copy, so a
    # schema change applied on only one side gets silently reverted on the next sync.
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS run_week DATE")
    # score_asof_date: the observation date the tier was computed from. Added in the
    # Phase 1 event-frame rebuild so staleness is a recorded fact rather than something
    # a later audit has to infer. Rows written before it exists stay NULL — those are
    # the pre-rebuild calls, whose score came from the previous completed event.
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS score_asof_date DATE")

    # ---- Audit remediation P4.2 (audit/PHASE0_AUDIT_REV2.md) --------------------
    # void_for_track_record: this call may be read as history, but must NEVER accrue
    # into a published track record. It is a fact about the call, not about the row's
    # age, so every consumer filters on the flag instead of hard-coding a date.
    # Kept here, in the self-migration, so the marking survives a DB that is recreated,
    # restored or re-synced; the UPDATE below is idempotent.
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS "
                "void_for_track_record BOOLEAN DEFAULT FALSE")
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS void_reason TEXT")
    con.execute("UPDATE predictions SET void_for_track_record = FALSE "
                "WHERE void_for_track_record IS NULL")
    # The 10 pre-audit calls (prediction_asof_date 2026-08-31, commit f3dd1e2). Their
    # tier/risk_score came from the stock's PREVIOUS completed event (Issue 2), scored
    # off a chain built on mismeasured before-open reactions (Issue 1). Preserved in
    # full as history; stamped 0.3.1-preaudit and voided for track-record purposes.
    con.execute("""
        UPDATE predictions
        SET model_version         = '0.3.1-preaudit',
            void_for_track_record = TRUE,
            void_reason           = 'Pre-audit feature chain (mismeasured BMO outcomes; '
                                    'score inherited from the previous completed event). '
                                    'Void for track record per audit/PHASE0_AUDIT_REV2.md P4.2.'
        WHERE prediction_asof_date <= DATE '2026-08-31'
          AND model_version IN ('0.3.1', '0.3.1-preaudit')
    """)
    # Every other 0.3.1 call — 2026-09-06 to 2026-10-12, and any merged in later — came
    # from the same retired scorer. Voided here, in the self-migration, for the same reason
    # as above: it must survive a DB that is restored or merged from another copy. Only the
    # flag and the reason are set; model_version, tier, score, dates and git_commit stay
    # exactly as published, and a row something has already voided keeps its reason.
    con.execute("""
        UPDATE predictions
        SET void_for_track_record = TRUE,
            void_reason = ? || CASE WHEN score_asof_date IS NULL THEN ? ELSE '' END
        WHERE model_version = '0.3.1'
          AND NOT COALESCE(void_for_track_record, FALSE)
    """, [LEGACY_0_3_1_VOID_REASON, LEGACY_STALE_SCORE_NOTE])
    con.execute("""
        UPDATE predictions
        SET run_week = date_trunc('week', prediction_asof_date)
        WHERE run_week IS NULL
    """)

    # ---- Publication identity (2026-10-14, audit H1/H2) ------------------------------
    # One row per published call per GENERATION (publishing/generation.py), appended and
    # never updated. The old key — one row per event per run DAY, upserted — let a second
    # publication on the same day overwrite the first public call (H2), and a date cannot
    # say whether a call went public before a same-day announcement (H1).
    #   published_at     when the generation was verified live (timezone-aware, receipt)
    #   generation_id    the publication generation; NULL on legacy rows
    #   artifact_sha256  SHA-256 of that generation's calls file
    #   call_sha256      hash of the call's content: equal hash = the same call
    #   revision         1 for an event's first published call, +1 per changed call
    # Legacy rows keep NULL in all five: their publication time was never recorded, so
    # they can never qualify for a track record (they are void anyway).
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS published_at TIMESTAMPTZ")
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS generation_id TEXT")
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS artifact_sha256 TEXT")
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS call_sha256 TEXT")
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS revision INTEGER")
    con.execute("DROP INDEX IF EXISTS predictions_uq")
    con.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS predictions_publication_uq
        ON predictions(stock, earnings_date, generation_id);
    """)

    # The FIRST call archived per event, any model version (history; predictions_range).
    # Ordered by publication, then revision; legacy rows (no published_at) by their date.
    con.execute("DROP VIEW IF EXISTS predictions_week_open")
    con.execute("""
        CREATE OR REPLACE VIEW predictions_first_call AS
        SELECT DISTINCT ON (stock, earnings_date) *
        FROM predictions
        ORDER BY stock, earnings_date, prediction_asof_date, published_at NULLS FIRST, revision;
    """)

    # ---- 0.4.0 Model B fields (added 2026-10-04) ------------------------------------
    # The raw signal and usable-prior count behind each call, so a call can be checked
    # against the model as it was. NULL on every row written before 0.4.0. Added, never
    # dropped: the legacy columns (is_high_conviction, the drift/surprise flags) stay for
    # the old rows and are NULL on Model B rows.
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS model_b_hist_mean_abs DOUBLE")
    con.execute("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS model_b_n_prior INTEGER")

    # The track-record-safe slice, re-created on every call so a change here reaches
    # existing databases — but only databases this function runs on, which is the archiver
    # alone. Readers open the archive read-only and cannot migrate it, so they never read
    # this view: they call read_track_record(), which runs the same SELECT on the table.
    con.execute(f"CREATE OR REPLACE VIEW predictions_track_record AS {track_record_select()}")


# The columns a track-record call needs; an archive without them holds no eligible call.
TRACK_RECORD_REQUIRED_COLS = {"model_version", "score_asof_date", "published_at"}


def track_record_select(has_void_flag: bool = True) -> str:
    """The CONSERVATIVE track record, in SQL: the earliest eligible publication per event.

    Eligible = a model version in TRACK_RECORD_MODEL_VERSIONS, not voided, scored from data
    before the event (score_asof_date < earnings_date), and PUBLISHED BEFORE THE REPORT DAY
    BEGAN in New York (published_at < 00:00 America/New_York on earnings_date). That last
    rule needs no announcement time, so it is the one the stored view can apply; it
    excludes every same-day publication. read_track_record() can also admit a same-day
    publication that provably went out before the observed announcement.

    Eligibility is in WHERE, which runs before DISTINCT ON picks the first call, so an
    ineligible earlier call (voided, legacy, or published too late) never hides a later
    eligible one; the order is publication time, then revision — never insertion order.
    Pre-0.4 calls (0.3.1, 0.3.1-preaudit) never enter it; they stay in `predictions` as
    history. ANY published or marketing number must come from this."""
    versions = ", ".join(f"'{v}'" for v in TRACK_RECORD_MODEL_VERSIONS)
    void = "AND NOT COALESCE(void_for_track_record, FALSE)" if has_void_flag else ""
    return f"""
        SELECT DISTINCT ON (stock, earnings_date) *
        FROM predictions
        WHERE model_version IN ({versions})
          {void}
          AND score_asof_date < earnings_date
          AND published_at IS NOT NULL
          AND published_at < timezone('America/New_York', CAST(earnings_date AS TIMESTAMP))
        ORDER BY stock, earnings_date, published_at, revision"""


def _publication_deadline(calls: pd.DataFrame, announcements: pd.DataFrame | None) -> pd.Series:
    """Per call, the instant it had to be public by: the OBSERVED announcement time where
    one is known, else the start of the report day in New York (the conservative rule).

    An announcement time is trusted only when it was observed at or after the moment it
    names — a pre-event observation is a schedule, which can move (CLAUDE.md), and an
    unknown provenance is treated the same way."""
    from utilities.time_utilities import NY_TZ
    day_start = (pd.to_datetime(calls["earnings_date"]).dt.tz_localize(NY_TZ)
                 .dt.tz_convert("UTC").reset_index(drop=True))
    if announcements is None or announcements.empty:
        return day_start
    a = announcements[["stock", "earnings_date", "announce_ts_ny", "announce_ts_observed_at"]].copy()
    a["earnings_date"] = pd.to_datetime(a["earnings_date"])
    a = a.drop_duplicates(["stock", "earnings_date"])
    m = calls[["stock"]].assign(earnings_date=pd.to_datetime(calls["earnings_date"])).merge(
        a, on=["stock", "earnings_date"], how="left")
    ts = pd.to_datetime(m["announce_ts_ny"])
    seen = pd.to_datetime(m["announce_ts_observed_at"])
    trusted = ts.notna() & seen.notna() & (seen >= ts)
    actual = ts.dt.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    return actual.where(trusted & actual.notna(), day_start)


def read_track_record(con, announcements: pd.DataFrame | None = None) -> pd.DataFrame:
    """The track record: the earliest ELIGIBLE publication per event, computed from the
    `predictions` table — never read from the stored predictions_track_record view, which
    is only as current as the last migration of that file (the archive at 5cc7e64 had one
    returning 20 legacy 0.3.1 calls).

    Eligible = as track_record_select(), except the publication deadline: with
    `announcements` (stock, earnings_date, announce_ts_ny, announce_ts_observed_at — the
    event frame's columns) a call published on the report day still counts if it went out
    before the observed announcement; without them, or where the time is unknown or only
    a schedule, it must predate the report day (conservative). Works read-only and on any
    schema: an archive without the publication columns holds no eligible call."""
    try:
        cols = [r[0] for r in con.execute("DESCRIBE predictions").fetchall()]
    except duckdb.CatalogException:
        return pd.DataFrame()
    if not TRACK_RECORD_REQUIRED_COLS <= set(cols):
        return pd.DataFrame(columns=cols)
    versions = ", ".join(f"'{v}'" for v in TRACK_RECORD_MODEL_VERSIONS)
    void = "AND NOT COALESCE(void_for_track_record, FALSE)" if "void_for_track_record" in cols else ""
    cand = con.execute(f"""
        SELECT * FROM predictions
        WHERE model_version IN ({versions}) {void}
          AND score_asof_date < earnings_date
          AND published_at IS NOT NULL""").df()
    if cand.empty:
        return cand
    published = pd.to_datetime(cand["published_at"], utc=True).reset_index(drop=True)
    deadline = _publication_deadline(cand, announcements)
    eligible = cand[(published < deadline).values]
    return (eligible.sort_values(["stock", "earnings_date", "published_at", "revision"],
                                 kind="mergesort")
            .drop_duplicates(["stock", "earnings_date"], keep="first")
            .reset_index(drop=True))


def merge_tables(con):
    """
        Tables:
        prices (
            stock TEXT,
            date  DATE,
            price DOUBLE,
            ingested_at TIMESTAMP
        )

        earnings (
            stock TEXT,
            earnings_date DATE,
            fiscal_end_date DATE,
            reported_eps DOUBLE,
            estimated_eps DOUBLE,
            surprise_percentage DOUBLE,
            ingested_at TIMESTAMP
        )

        stock_data (
            stock TEXT PRIMARY KEY,
            company_name TEXT,
            sector TEXT,
            sub_sector TEXT,
            ingested_at TIMESTAMP
        )
    """
    con.execute("""
        CREATE TABLE IF NOT EXISTS merged_stock_data AS 
        SELECT p.stock, p.date, p.price, p.ingested_at,
            e.earnings_date, e.fiscal_end_date, e.reported_eps, e.estimated_eps, e.surprise_percentage,
            sd.sector, sd.sub_sector
        FROM prices p 
        LEFT JOIN earnings e ON p.stock = e.stock AND p.date = e.earnings_date
        LEFT JOIN stock_data sd ON p.stock = sd.stock;
        """)


def _date_evidence(announce_ts_source) -> int:
    """How strongly a row's DATE is backed by an observed announcement.

    A timestamp is only ever attached to a row whose date the provider agreed with
    (ingestion and the seed loader both match on the exact date), so a row carrying one
    has its date confirmed by that provider. Benzinga's confirmed dates are the most
    reliable (audit/BENZINGA_EARNINGS_AUDIT.md); yfinance's older dates are occasionally
    a day off. A row with no timestamp — typically AlphaVantage history, whose recent
    report dates often run days to weeks late — has no independent backing at all.
    """
    if announce_ts_source is None:
        return 0
    return 2 if str(announce_ts_source).startswith("massive_benzinga:") else 1


def clean_duplicate_earnings_from_db(con, window_days=30):
    """Delete duplicate earnings rows from the DB where two dates for the same stock
    fall within window_days of each other and at least one has reported_eps (confirmed
    past event). Keeps the higher-quality row: prefers reported_eps not null, then —
    when both are confirmed — the row whose date is backed by an observed announcement
    time (see `_date_evidence`), then the later date. Pairs where both are NULL are left
    alone — those are upcoming/unconfirmed events handled by
    validate_upcoming_earnings_dates.
    """
    pairs = con.execute("""
        SELECT e1.stock,
               e1.earnings_date AS date1, e1.reported_eps AS eps1,
               e2.earnings_date AS date2, e2.reported_eps AS eps2,
               e1.announce_ts_source AS src1, e2.announce_ts_source AS src2
        FROM earnings e1
        JOIN earnings e2
          ON e1.stock = e2.stock
         AND e1.earnings_date < e2.earnings_date
         AND (e2.earnings_date - e1.earnings_date) <= ?
        WHERE e1.reported_eps IS NOT NULL OR e2.reported_eps IS NOT NULL
    """, [window_days]).fetchall()

    if not pairs:
        return

    to_delete = []
    for stock, date1, eps1, date2, eps2, src1, src2 in pairs:
        has1, has2 = eps1 is not None, eps2 is not None
        if has1 and not has2:
            to_delete.append((stock, date2))
        elif has2 and not has1:
            to_delete.append((stock, date1))
        elif _date_evidence(src1) > _date_evidence(src2):
            to_delete.append((stock, date2))
        elif _date_evidence(src2) > _date_evidence(src1):
            to_delete.append((stock, date1))
        else:
            to_delete.append((stock, date1))  # equal evidence — keep later date

    for stock, drop_date in to_delete:
        con.execute(
            "DELETE FROM earnings WHERE stock = ? AND earnings_date = ?",
            [stock, drop_date]
        )
    logger.info(f"clean_duplicate_earnings: removed {len(to_delete)} duplicate rows from DB.")


def stock_already_in_prices_db(con, stock: str) -> bool:
    n = con.execute("SELECT COUNT(*) FROM prices WHERE stock = ?;", [stock]).fetchone()[0]
    return n > 0

def get_max_dates_by_stock(con, table: str, date_col: str) -> dict[str, object]:
    rows = con.execute(f"""
        SELECT stock, MAX({date_col}) AS max_date
        FROM {table}
        GROUP BY stock
    """).fetchall()
    return {stock: max_date for stock, max_date in rows}

def test_db(con):
    print("\n\n---------------------\n")
    # Describe all tables
    print("Table description in the DB:")
    print(con.execute(
        """SELECT
        table_name,
        column_name,
        data_type
        FROM information_schema.columns
        ORDER BY table_name, ordinal_position; """).fetchall())
    
    earnings_db_df = con.execute("""
        SELECT *
        FROM earnings
        ORDER BY stock,earnings_date; """).df()
    
    #earnings_db_df.to_csv("earnings_db_df.csv",index=False)
    prices_count_df = con.execute("""
        SELECT stock, COUNT(*) n, MIN(date) mind, MAX(date) maxd
        FROM prices
        GROUP BY stock
        ORDER BY stock
    """).df()   
    # prices_count_df.to_csv("count_prices_db_test.csv",index=False)
    # print("\ncreated test db in count_db_test.csv\n")
    
    testing_if_all_fetched = con.execute("""
        WITH mx AS (SELECT MAX(date) AS global_max FROM prices)
        SELECT p.stock, MAX(p.date) AS max_date
        FROM prices p, mx
        GROUP BY p.stock, mx.global_max
        HAVING MAX(p.date) < mx.global_max
        ORDER BY max_date
        """).df()

    print(testing_if_all_fetched.head())
    print(con.execute("SELECT COUNT(DISTINCT stock) FROM prices").fetchone())
    print(con.execute("SELECT DISTINCT stock FROM prices ORDER BY stock").fetchdf().head())
    print(con.execute("SELECT COUNT(*) FROM prices").fetchone())

    # ---------------------
    # Earnings Table
    # ---------------------

    print("\n\n---------------------\nEarnings Table\n")
    earnings_count_df = con.execute("""
        SELECT stock, COUNT(*) n, MIN(earnings_date) mind, MAX(earnings_date) maxd
        FROM earnings
        GROUP BY stock
        ORDER BY stock
    """).df()   
    # earnings_count_df.to_csv("count_earnings_db_test.csv",index=False)
    # print("\ncreated earnings_count_df.csv\n")
    testing_if_all_fetched = con.execute("""
        WITH mx AS (SELECT MAX(earnings_date) AS global_max FROM earnings)
        SELECT e.stock, MAX(e.earnings_date) AS max_earnings_date
        FROM earnings e, mx
        GROUP BY e.stock, mx.global_max
        HAVING MAX(e.earnings_date) < mx.global_max
        ORDER BY max_earnings_date
        """).df()

    print(testing_if_all_fetched.head())
    print("Number of unique stocks in earnings: ", con.execute("SELECT COUNT(DISTINCT stock) FROM earnings").fetchone())
    print(con.execute("SELECT DISTINCT stock FROM earnings ORDER BY stock").df().head())
    print("Number of rows in earnings: ", con.execute("SELECT COUNT(*) FROM earnings").fetchone())

    # ---------------------
    # Stock Sector Table
    # ---------------------
    print("\n\n---------------------\nStock Sector Table\n")
    print(con.execute("SELECT * FROM stock_data;").df().head())
    print(con.execute("SELECT COUNT(*) FROM stock_data;").fetchone())

    stock_sector_count_df = con.execute("""
        SELECT stock, COUNT(*) n
        FROM stock_data
        GROUP BY stock
        ORDER BY stock
    """).df()   
    print(stock_sector_count_df.head())
    print("Number of unique stocks in stock_data: ", con.execute("SELECT COUNT(DISTINCT stock) FROM earnings").fetchone())
    print(con.execute("SELECT DISTINCT stock FROM stock_data ORDER BY stock").df().head())
    print("Number of rows in stock_data: ", con.execute("SELECT COUNT(*) FROM stock_data").fetchone())

    # ---------------------
    # Merged Table
    # ---------------------
    print("\n\n---------------------\nMerged Table\n---------------------")

    print(con.execute("SELECT * FROM merged_stock_data").df().head())
    merged_count_df = con.execute("""
        SELECT stock, COUNT(*) n, MIN(date) min_date, MAX(date) max_date, MIN(earnings_date) min_earnigns_date, MAX(earnings_date) max_earnings_date
        FROM merged_stock_data
        GROUP BY stock
        ORDER BY stock
    """).df()   

    print(merged_count_df.head())
    print("Number of unique stocks in merged_stock_data: ", con.execute("SELECT COUNT(DISTINCT stock) FROM merged_stock_data").fetchone())
    print(con.execute("SELECT DISTINCT stock FROM merged_stock_data ORDER BY stock").df().head())
    print("Number of rows in merged_stock_data: ", con.execute("SELECT COUNT(*) FROM merged_stock_data").fetchone())


def join_dfs_by_stock_and_date(df, right_df, right_date_col, value_cols):
    """Join right_df onto df matching on stock AND date, not stock alone.

    Each row gets the most recent right_df entry dated on or before that row's own
    date; rows older than the earliest entry get NaN. Matching on stock alone (the
    previous behaviour) copied the newest values onto every historical row, so a 2008
    row carried 2026 data — lookahead that silently poisons any backtest on these
    columns.

    right_date_col is the date column in right_df; value_cols are the columns it
    contributes. Row order and index of df are preserved.
    """
    import pandas as pd

    if right_df.empty:
        for col in value_cols + [right_date_col]:
            df[col] = float("nan")
        return df

    right_df = right_df.copy()
    right_df[right_date_col] = pd.to_datetime(right_df[right_date_col])
    right_df["right_date"]   = right_df[right_date_col]
    right_df = right_df.sort_values("right_date", kind="mergesort")

    out = df.copy()
    out["left_date"] = pd.to_datetime(out["date"])
    out["row_order"] = range(len(out))
    out = out.sort_values("left_date", kind="mergesort")

    merged = pd.merge_asof(
        out, right_df,
        left_on="left_date", right_on="right_date",
        by="stock", direction="backward",
    )
    merged = merged.sort_values("row_order", kind="mergesort")
    merged = merged.drop(columns=["left_date", "row_order", "right_date"])
    merged.index = df.index
    return merged


def join_iv(df, con):
    """Join implied-volatility readings onto df by stock and date.

    NaN for rows dated before IV collection began.

    Only snapshots whose option expiry falls after the stock's next earnings date as
    the earnings table records it NOW. A snapshot picks the first expiry after the
    earnings date known on the day; when that date later moves (MU was collected
    against Sep 23 with a Sep 25 expiry, then reported Sep 30), the snapshot priced
    ordinary volatility rather than the earnings event. Checking against the current
    table drops those automatically once the date is corrected.
    """
    iv_df = con.execute("""
        SELECT DISTINCT ON (i.stock, i.snapshot_date)
               i.stock, i.expected_move_pct, i.atm_iv, i.expiry_used AS iv_expiry_used,
               i.snapshot_date AS iv_snapshot_date
        FROM iv_snapshots i
        WHERE i.expiry_used > (
            SELECT MIN(e.earnings_date) FROM earnings e
            WHERE e.stock = i.stock AND e.earnings_date > i.snapshot_date
        )
        ORDER BY i.stock, i.snapshot_date, i.snapshot_hour DESC
    """).fetch_df()
    # iv_expiry_used travels with the snapshot so the event frame can check the snapshot
    # against the event it ends up beside (pipeline/events.attach_iv_context_status):
    # this as-of join carries the latest snapshot forward to every later row.
    return join_dfs_by_stock_and_date(
        df, iv_df, "iv_snapshot_date", ["expected_move_pct", "atm_iv", "iv_expiry_used"]
    )


def join_eps_estimates(df, con):
    """Join analyst EPS estimates onto df by stock and date.

    NaN for rows dated before estimate collection began.
    """
    eps_cols = [
        "eps_avg", "eps_high", "eps_low", "eps_num_analysts",
        "eps_dispersion", "eps_revision_momentum",
        "eps_trend_7d", "eps_trend_30d", "eps_trend_60d", "eps_trend_90d",
        "eps_revisions_up_7d", "eps_revisions_down_7d",
        "eps_revisions_up_30d", "eps_revisions_down_30d",
        "revenue_avg", "revenue_high", "revenue_low",
    ]
    eps_df = con.execute("""
        SELECT DISTINCT ON (stock, snapshot_date)
            stock, eps_avg, eps_high, eps_low, eps_num_analysts,
            eps_dispersion, eps_revision_momentum,
            eps_trend_7d, eps_trend_30d, eps_trend_60d, eps_trend_90d,
            eps_revisions_up_7d, eps_revisions_down_7d,
            eps_revisions_up_30d, eps_revisions_down_30d,
            revenue_avg, revenue_high, revenue_low,
            snapshot_date AS eps_snapshot_date
        FROM eps_estimates
        ORDER BY stock, snapshot_date
    """).fetch_df()
    return join_dfs_by_stock_and_date(df, eps_df, "eps_snapshot_date", eps_cols)

def verify_tables_existence(con):
    create_prices_table_if_not_exists(con)
    create_earnings_table_if_not_exists(con)
    create_sectors_data_table_if_not_exists(con)
    create_iv_table_if_not_exists(con)
    create_eps_estimates_table_if_not_exists(con)
    # create_predictions_table_if_not_exists is deliberately NOT called here: predictions
    # live in PREDICTIONS_DB_PATH, not this DB. publishing/archive_calls.py creates it there.
    print("DB Tables Set Up")


def incremental_of_full_ingestion_from_db(con, lookback_days):
    if lookback_days is not None:
        cutoff = (date.today() - timedelta(days=lookback_days)).isoformat()
        prices_df = con.execute(
            "SELECT stock, price, date FROM prices WHERE date >= ? ORDER BY stock, date",
            [cutoff]
        ).fetch_df()
        # Include recent past + all future earnings so merge_asof attaches
        # the correct upcoming earnings_date to each recent price row.
        earnings_df = con.execute(
            "SELECT stock, earnings_date, reported_eps, estimated_eps, surprise_percentage "
            "FROM earnings WHERE earnings_date >= ? ORDER BY stock, earnings_date",
            [cutoff]
        ).fetch_df()
    else:
        prices_df = con.execute(
            "SELECT stock, price, date FROM prices ORDER BY stock, date"
        ).fetch_df()
        earnings_df = con.execute(
            "SELECT stock, earnings_date, reported_eps, estimated_eps, surprise_percentage "
            "FROM earnings ORDER BY stock, earnings_date"
        ).fetch_df()
    return prices_df, earnings_df
