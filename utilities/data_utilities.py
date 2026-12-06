import os
from datetime import date, timedelta
import pandas as pd
from dotenv import load_dotenv
from pathlib import Path

from config import STOCK_LIST_PATH
from utilities.time_utilities import today_ny
# ------------------------------------------------------------
# Formatting utilities 
# ------------------------------------------------------------
def parse_date(column_name):
    """
        Parse 'YYYY-MM-DD' into datetime.date. 
        Returns None on failure.
    """
    try:
        return pd.to_datetime(column_name, errors="coerce")
    except Exception:
        raise ValueError (f"parse_date got an invalid input at column {column_name}")
    
def parse_numeric(column_name: pd.Series) -> pd.Series:
    """
        Coerce a Series to numeric.
        Non-parsable values become NaN.
    """
    try:
        return pd.to_numeric(column_name, errors="coerce")
    except Exception:
        raise ValueError ("parse_numeric got an invalid input")
    
def change_column_name(df, list_of_col_names, correct_col_name):
    for col_name in df.columns:
        if col_name in list_of_col_names:
            df = df.rename(columns = {col_name: correct_col_name})
            return df
    return df

def to_float_or_none(x):
    if x in (None, "None", ""):
        return None
    return float(x)

# ------------------------------------------------------------
# Merging utilities 
# ------------------------------------------------------------

def dedup_earnings(earnings_df, window_days=30):
    df = earnings_df.sort_values(["stock", "earnings_date"]).reset_index(drop=True).copy()
    df["_prev_date"] = df.groupby("stock")["earnings_date"].shift(1)
    df["_gap"] = (df["earnings_date"] - df["_prev_date"]).dt.days
    df["_has_eps"] = df["reported_eps"].notna()

    drop_idx = set()
    for i in df.index[df["_gap"] <= window_days]:
        prev_i = i - 1
        if prev_i in drop_idx:
            continue
        if df.at[i, "_has_eps"] and not df.at[prev_i, "_has_eps"]:
            drop_idx.add(prev_i)
        elif not df.at[i, "_has_eps"] and df.at[prev_i, "_has_eps"]:
            drop_idx.add(i)
        else:
            drop_idx.add(prev_i)  # equal quality — keep later date

    if drop_idx:
        print(f"  dedup_earnings: removed {len(drop_idx)} duplicate rows (window={window_days}d)")

    return df.drop(index=drop_idx).drop(columns=["_prev_date", "_gap", "_has_eps"]).reset_index(drop=True)


def merge_prices_earnings_dates(stock_prices, earnings_dates):
    merged_df = pd.merge_asof(
        stock_prices, earnings_dates, left_on='date',
        right_on = 'earnings_date', by = "stock", direction="forward") 
    # Merge the result with EPS data
    return merged_df

def map_sector_data_to_main_df(main_df: pd.DataFrame,sector_df:pd.DataFrame):
    sector_df = sector_df.drop(columns=["company_name","ingested_at","status","reason"])
    merged_df = main_df.merge(sector_df, on="stock", validate="m:1")
    return merged_df

# ------------------------------------------------------------
# Misc utilities 
# ------------------------------------------------------------
def assert_df_fresh(df, max_stale_days=10):
    max_date = pd.to_datetime(df["date"]).max().date()
    cutoff = date.today() - timedelta(days=max_stale_days)
    if max_date < cutoff:
        raise RuntimeError(
            f"Pipeline output looks stale — max price date is {max_date}, "
            f"expected >= {cutoff}. Check that all stages ran to completion."
        )

def directory_checks():
    Path("data").mkdir(exist_ok=True)
    Path("db").mkdir(exist_ok=True)
    Path("output").mkdir(exist_ok=True)

def get_alpha_vantage_api_key() -> str:
    load_dotenv() 
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing ALPHAVANTAGE_API_KEY environment variable"
        )
    return api_key

def read_stocks_to_fetch(con=None, active_only: bool = False) -> list[str]:
    """
        Reads stocks from a file. Supports:
        - .txt: one stock per line
        - .csv: column named symbol/ticker/stock
        Returns a list of all unique stocks (uppercase, no spaces)

        If active_only=True (requires con), tickers marked status='inactive'
        in stock_data (delisted/merged/renamed, reconciled against the live
        S&P 500 list in ingestion/fetch_sp500_sectors.py) are excluded.
        A ticker not yet in stock_data at all is treated as active.
    """
    path = Path(STOCK_LIST_PATH)
    if path.suffix.lower() == ".csv":
        stock_prices_df = pd.read_csv(path)
        col = None
        for c in ("stock", "symbol", "ticker","Stock", "Symbol", "Ticker"):
            if c in stock_prices_df.columns:
                col = c
                break
        if col is None:
            raise ValueError(f"CSV must contain a symbol/ticker/stock column. Found: {list(stock_prices_df.columns)}")
        stocks = stock_prices_df[col].astype(str).str.strip().tolist()
        # print(f"{len(stocks)} Stock Names Imported from {STOCK_LIST_PATH} File")
    else:
        stocks = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
        print(f"{len(stocks)} Stocks Imported from .txt File")

    # Basic cleanup
    stocks = [t.replace(" ", "").upper() for t in stocks if t]
    # dedupe preserve order
    seen = set()
    out = []
    for stock in stocks:
        if stock and stock != "NAN" and stock not in seen:
            out.append(stock)
            seen.add(stock)

    if active_only:
        if con is None:
            raise ValueError("active_only=True requires a con")
        inactive = {
            row[0] for row in
            con.execute("SELECT stock FROM stock_data WHERE status = 'inactive'").fetchall()
        }
        out = [s for s in out if s not in inactive]

    return out

def work_week_window(today=None, weeks: int = 1, current_week: bool = False):
    """
    Return (start, end) for a whole Mon-Fri work week — the window both the weekly
    digest and the predictions snapshot select on, so the record always matches what
    was published. They were computed separately before and drifted: a Friday run
    emailed four calls the predictions table never recorded.

    Default is the next COMPLETE work week. Running on a Monday that is this week;
    any other day this week is already part-spent, so it is next week's block. The
    consequence is deliberate — run on a Tuesday and the rest of that week is never
    published, because it is no longer a whole week.

    current_week=True overrides that and returns this week's Mon-Fri whatever day it
    is run, for re-sending or reviewing the week already in progress.

    weeks=2 extends to the Friday of the following block (two whole work weeks).

    Ends on Friday, never Sunday: a handful of stocks carry source dates landing on a
    weekend, which are bad data rather than real events.

    `today` defaults to the NEW YORK calendar date (utilities.time_utilities.today_ny),
    never the host's: at 20:00 on a New York Monday a Swiss host's `date.today()` is
    already Tuesday, which would select next week. A publication freezes the window it
    chose in its generation manifest (publishing/generation.py) so the archive and the
    digest never recompute it.
    """
    today = pd.Timestamp(today if today is not None else today_ny()).normalize()
    if current_week or today.weekday() == 0:
        start = today - timedelta(days=today.weekday())          # Monday of this week
    else:
        start = today + timedelta(days=7 - today.weekday())      # Monday of next week
    end = start + timedelta(days=4 + 7 * (max(weeks, 1) - 1))    # Friday of the last block
    return start, end


def in_work_week_window(dates, start, end) -> pd.Series:
    """True where a date lies in [start, end] AND on a weekday — the one selection rule for
    a reporting window. A two-week window runs Monday to the following Friday, so the
    weekend in its middle has to be excluded by the day, not by the bounds; weekend
    earnings dates are bad source data, never published or archived calls."""
    d = pd.to_datetime(pd.Series(dates))
    return d.between(pd.Timestamp(start), pd.Timestamp(end)) & (d.dt.weekday < 5)


def week_block_window(weeks_back: int | None = None, weeks_forward: int | None = None,
                      monday=None, weeks: int = 1, today=None):
    """
    Return (start, end) for N whole Mon-Fri work weeks, looking backward, forward, or
    from an explicit Monday. The block arithmetic every week-windowed reader needs, in
    one place — analysis/last_week_results.py and the predictions archiver each grew their
    own before this.

    Exactly one of weeks_back / weeks_forward / monday must be given.

      weeks_back=12    the 12 COMPLETE work weeks ending last Friday. The current week
                       is excluded whatever day it is run, because it is part-spent —
                       the same rule work_week_window applies going forward. Run on a
                       Saturday or Sunday the just-finished Mon-Fri counts as complete
                       and is the last block (matching last_week_results._week_bounds).
      weeks_forward=4  delegates to work_week_window(weeks=4), so a forward window is
                       byte-identical to the one the weekly digest and the predictions
                       snapshot publish on.
      monday=D         D must be a Monday; the window is `weeks` blocks starting there.
                       Rejected rather than snapped: a caller passing a Wednesday means
                       something we would have to guess at.
    """
    given = [x is not None for x in (weeks_back, weeks_forward, monday)]
    if sum(given) != 1:
        raise ValueError("week_block_window: pass exactly one of weeks_back, "
                         "weeks_forward, monday")

    if monday is not None:
        start = pd.Timestamp(monday).normalize()
        if start.weekday() != 0:
            raise ValueError(f"monday={start.date()} is a "
                             f"{start.day_name()}, not a Monday")
        return start, start + timedelta(days=4 + 7 * (max(weeks, 1) - 1))

    if weeks_forward is not None:
        if weeks_forward < 1:
            raise ValueError("weeks_forward must be >= 1")
        return work_week_window(today=today, weeks=weeks_forward)

    if weeks_back < 1:
        raise ValueError("weeks_back must be >= 1")
    today = pd.Timestamp(today if today is not None else today_ny()).normalize()
    if today.weekday() >= 5:                       # Sat/Sun: this week's Mon-Fri is done
        today = today + timedelta(days=7 - today.weekday())
    this_monday = today - timedelta(days=today.weekday())
    return this_monday - timedelta(days=7 * weeks_back), this_monday - timedelta(days=3)
