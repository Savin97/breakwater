# pipeline/stage2.py
import duckdb
from config import DB_PATH
from utilities.data_utilities import (
    parse_date, parse_numeric,
    dedup_earnings,
    merge_prices_earnings_dates,
    map_sector_data_to_main_df,
    assert_df_fresh)
from utilities.db_utilities import (join_iv, join_eps_estimates, incremental_of_full_ingestion_from_db,
                                    assert_no_open_price_issues)
def stage2(lookback_days=None):
    """
    Stage 2 — Data Ingestion.

    lookback_days=None  (default): full load — all historical prices and earnings.
    lookback_days=N     (incremental): loads only the last N days of prices plus
                        earnings dates within the same window (past + all future),
                        giving a ~45K-row DataFrame instead of 2.8M rows.
                        90 days is sufficient warm-up for the longest rolling window (drift_60d).

    Returns a DataFrame:
        stock | price | date | earnings_date | sector | sub_sector |
        estimated_eps | reported_eps | surprise_percentage |
        expected_move_pct | atm_iv | iv_snapshot_date
    """
    print("--------------------\nStage 2 - Data Ingestion...")
    con = duckdb.connect(DB_PATH)    
    # A stock whose price basis ingestion could not establish must not reach any output.
    assert_no_open_price_issues(con)
    prices_df, earnings_df = incremental_of_full_ingestion_from_db(con, lookback_days)
    stock_data_df = con.execute("SELECT * FROM stock_data ORDER BY stock").fetch_df()

    prices_df["date"] = parse_date(prices_df["date"])
    earnings_df["earnings_date"] = parse_date(earnings_df["earnings_date"])
    earnings_df = dedup_earnings(earnings_df)
    prices_df = prices_df.sort_values("date")
    earnings_df = earnings_df.sort_values("earnings_date")

    df = map_sector_data_to_main_df(prices_df, stock_data_df)
    df = merge_prices_earnings_dates(df, earnings_df)
    df = df.sort_values(["stock", "date"]).reset_index(drop=True)
    df["date"] = parse_date(df["date"])
    df["earnings_date"] = parse_date(df["earnings_date"])
    df["price"] = parse_numeric(df["price"])

    df = join_iv(df, con)
    df = join_eps_estimates(df, con)
    
    con.close()
    assert_df_fresh(df)
    print("Stage 2 DONE")
    return df