"""The project's one time convention, and the helpers that enforce it.

The convention
--------------
Every announcement-timing column in the `earnings` table is **naive America/New_York
wall-clock time**:

    announce_ts_ny            when the announcement happened, NY wall clock
    announce_ts_observed_at   when the provider was observed saying so, NY wall clock

They are stored naive because the market they describe is a New York market: 09:30 and
16:00 are NY wall-clock facts, and `feature_engineering.announcement_timing` classifies
BMO/AMC by comparing the clock against those two numbers. Anything written into either
column must therefore be produced by `now_ny()` (or converted with `to_ny_wall_clock`),
never by `datetime.now()`.

Why this matters
----------------
`datetime.now()` returns the wall clock of whichever machine happens to run the pipeline.
The refresh rule in `ingestion.fetch_earnings_dates` compares `announce_ts_observed_at`
directly against `announce_ts_ny` to decide whether a stored timestamp is still a
SCHEDULE (refreshable) or an after-the-fact OBSERVATION (frozen forever). On a host east
of New York — UTC, or Israel at UTC+2/+3 — a machine-local `datetime.now()` taken hours
BEFORE an announcement reads as a number LARGER than the NY announcement time, so a
schedule is misclassified as an observation and frozen permanently. The classification
must depend on the New York event clock, not on the host's timezone.

`ingested_at` is deliberately NOT covered by this convention. It is a legacy operational
column written by several ingesters in machine-local time, and its historical values
cannot be reinterpreted after the fact; see `MAX_HOST_CLOCK_AHEAD_OF_NY_HOURS`.
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")

# The widest a machine-local wall clock can run AHEAD of New York's: UTC+14 (Kiribati)
# against New York on EST (UTC-5) is 19 hours. Used to interpret legacy `ingested_at`
# values, whose timezone convention is unknown and unrecoverable — subtracting this makes
# `ingested_at - MAX_HOST_CLOCK_AHEAD_OF_NY_HOURS` a guaranteed LOWER BOUND on the same
# instant expressed as NY wall clock, whatever host wrote it. See
# `ingestion.fetch_earnings_dates._REFRESH_ANNOUNCE_TS_SQL` for how the bound is used and
# why erring toward "still a schedule" is the conservative direction.
MAX_HOST_CLOCK_AHEAD_OF_NY_HOURS = 19


def now_ny() -> datetime:
    """Current New York wall-clock time, naive — the only clock this project observes.

    Identical on every host: it reads the absolute instant and renders it in
    America/New_York, so a UTC box, an Israeli laptop and a New York server all produce
    the same value at the same moment. DST is handled by the zone itself, so the returned
    wall clock is what a clock on a Manhattan wall would read.
    """
    return datetime.now(NY_TZ).replace(tzinfo=None)


def today_ny(at: datetime | None = None):
    """The New York calendar date at instant `at` (tz-aware; default now).

    The one "what day is it" for anything that picks a reporting week: a run at 20:00 on a
    New York Monday is Monday here even on a Swiss or Israeli host, where `date.today()`
    already says Tuesday and would select the following week.
    """
    if at is None:
        return now_ny().date()
    if at.tzinfo is None:
        raise ValueError("today_ny needs a tz-aware instant")
    return at.astimezone(NY_TZ).date()


def to_ny_wall_clock(dt: datetime) -> datetime:
    """Render an instant as naive New York wall clock.

    A tz-aware datetime is converted; a naive one is assumed to ALREADY be NY wall clock
    and returned unchanged, because there is nothing to convert it from. Never pass a
    naive machine-local timestamp here — that assumption is exactly the bug this module
    exists to prevent.
    """
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(NY_TZ).replace(tzinfo=None)


def utc_to_ny_wall_clock(dt: datetime) -> datetime:
    """Render a naive UTC instant as naive New York wall clock."""
    return dt.replace(tzinfo=timezone.utc).astimezone(NY_TZ).replace(tzinfo=None)


# How long after a session's SCHEDULED close (16:00 ET, 13:00 on early-close days) its daily
# candle is accepted as that session's close. The exchange calendar says when trading
# stopped; it cannot say when the provider's daily bar holds the official closing-auction
# price instead of the last intraday trade. Two hours is a conservative margin for
# Yahoo's daily bars, not a guarantee — which is why price ingestion also re-fetches and
# replaces a 45-day window on every run (ingestion/fetch_prices), so a late revision by the
# provider is overwritten on the next run instead of persisting.
PRICE_CLOSE_SETTLE_HOURS = 2


def _nyse_schedule(start, end):
    import pandas_market_calendars as mcal
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)


def nyse_sessions(start, end) -> list:
    """Every NYSE regular-session date in [start, end] (holidays and weekends excluded)."""
    return [d.date() for d in _nyse_schedule(start, end).index]


def last_completed_session(at: datetime | None = None,
                           settle_hours: float = PRICE_CLOSE_SETTLE_HOURS):
    """The latest NYSE session whose closing price may be stored at instant `at`
    (tz-aware; default now): its scheduled close plus `settle_hours` has passed.

    Before the open, during the session and within the settle allowance after the close,
    that is the PREVIOUS session; weekends and holidays fall back to the last trading day;
    early closes (13:00 ET) count from 13:00. Instants are compared absolutely, so the host
    timezone and DST play no part.
    """
    import pandas as pd

    ts = pd.Timestamp(at if at is not None else datetime.now(timezone.utc))
    if ts.tzinfo is None:
        raise ValueError("last_completed_session needs a tz-aware instant")
    ts = ts.tz_convert("UTC")
    day = ts.tz_convert(NY_TZ).date()
    sched = _nyse_schedule(day - pd.Timedelta(days=20), day)
    done = sched[sched["market_close"] + pd.Timedelta(hours=settle_hours) <= ts]
    if done.empty:
        raise RuntimeError(f"no completed NYSE session in the 20 days before {day}")
    return done.index[-1].date()


def nyse_is_open(at: datetime | None = None) -> bool:
    """True if the NYSE regular session is open at instant `at` (tz-aware; default now).

    Uses the exchange calendar, so holidays (Labor Day 2026-09-07 was collected as if it
    were a trading day) and early closes (13:00 ET the day after Thanksgiving, when an
    18:00 UTC run would read post-close quotes) both count as closed. The comparison is
    between absolute instants, so the host's timezone plays no part.
    """
    import pandas as pd
    import pandas_market_calendars as mcal

    ts = pd.Timestamp(at if at is not None else datetime.now(timezone.utc))
    if ts.tzinfo is None:
        raise ValueError("nyse_is_open needs a tz-aware instant")
    ts = ts.tz_convert("UTC")
    day = ts.tz_convert(NY_TZ).date()
    schedule = mcal.get_calendar("NYSE").schedule(start_date=day, end_date=day)
    if schedule.empty:
        return False
    return bool(schedule["market_open"].iloc[0] <= ts < schedule["market_close"].iloc[0])
