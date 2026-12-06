# publishing/archive_calls.py
"""Record PUBLISHED calls in the prediction archive — append-only, one row per published
call per generation.

    python -m publishing.archive_calls --published --generation GEN   # scripts/full_workflow.sh only
    BREAKWATER_PREDICTIONS_DB=output/scratch.duckdb python -m publishing.archive_calls
    # scratch: any branch

The canonical archive (db/predictions.duckdb) is the prospective track record: a row there
says "this call was public at `published_at`". So nothing writes it as a side effect of
scoring — `run_pipeline` never archives — and the writer itself (not only this CLI)
refuses the canonical file unless it is handed a VERIFIED publication
(publishing/generation.load_publication: a generation whose receipt matched what the
server was actually serving) and the checkout is `master` (publishing/guard.py).

What a row records: the generation it was published in, the SHA-256 of that generation's
calls file, the timezone-aware publication time from the receipt, and the model version
the ARTIFACT says produced it (not whatever config the archiver happens to run).

History is never rewritten:
  * the same generation archived again (a retry) adds nothing — after its existing rows are
    checked field by field (content re-hashed, artifact, published_at); a row that differs
    is refused with the differences named, never overwritten (`archive_state`);
  * a later generation whose call for an event is identical to the latest one archived
    BEFORE it (published strictly earlier, with generation and artifact provenance) adds
    nothing — the earlier publication of that call stands. A call archived from a LATER
    publication never stands in for an earlier one;
  * a later generation that CHANGES an event's call appends a new revision. The original
    stays exactly as published, even when both happen on the same day, so the track
    record (utilities/db_utilities.read_track_record) can take the earliest eligible one.

The window is the whole Mon-Fri work week the digest mails — for a verified generation
the window FROZEN in its manifest at build (publishing/generation.resolve_window), never
one recomputed from the day the archiver runs — so the record is "first eligible
weekly-window call per event", not every call ever displayed. Events dated before the New
York day of publication are never archived (they had reported, or were reporting, before
anyone could see the call), and the track record additionally requires publication
before the announcement (utilities/db_utilities.track_record_select).

Recovery. Archiving records what WAS public; it publishes nothing. So a verified
generation is archived however long ago it went live — a run that died after the receipt,
retried days later, must not deadlock against `publishing.generation check-live`, which
refuses to replace a live generation that was never archived. Recovery keeps every
original fact: the generation id, the artifact hash, the calls, the frozen window and the
receipt's published_at (never the recovery time). The archiver says it is recovering when
the publication is older than MAX_PUBLICATION_AGE_HOURS and records that in archived.json.
Only the digest keeps a 24-hour limit: mailing an old generation would present old calls
as this week's.
"""
import argparse
import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone

import duckdb
import pandas as pd

import config
from publishing.generation import (PUBLICATION_ROOT, GenerationError, Publication,
                                   artifact_model_version, load_publication, mark_archived,
                                   resolve_window, sha256_file)
from publishing.guard import PublicationRefused, is_canonical_archive, require_production_branch
from utilities.data_utilities import in_work_week_window
from utilities.db_utilities import create_predictions_table_if_not_exists
from utilities.time_utilities import NY_TZ

PUBLISHED_CALLS = "output/upcoming_df.parquet"
# Older than this, archiving a verified generation is a RECOVERY of a past publication
# (labelled as such), not the run that just went live. It is never a reason to refuse.
MAX_PUBLICATION_AGE_HOURS = 24

# The content that identifies a call. Two publications with the same call hash published
# the same call; anything that changes one of these is a revision.
CALL_FIELDS = ("stock", "earnings_date", "tier", "risk_score", "model_b_hist_mean_abs",
               "model_b_n_prior", "score_asof_date", "model_version")


def _utcnow() -> pd.Timestamp:
    """The current instant (UTC). One function so tests can pin the clock."""
    return pd.Timestamp.now(tz="UTC")


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def _fmt(v) -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    if isinstance(v, float):
        return repr(round(v, 12))
    if isinstance(v, (pd.Timestamp, datetime)):
        return str(pd.Timestamp(v).date())
    return str(v)


def call_sha256(row) -> str:
    return hashlib.sha256("|".join(_fmt(row[f]) for f in CALL_FIELDS).encode()).hexdigest()


def scratch_publication(calls_path, now=None) -> Publication:
    """An UNVERIFIED publication for scratch archives (validation, tests)."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    calls = pd.read_parquet(calls_path)
    return Publication(generation_id=f"scratch-{now.strftime('%Y%m%dT%H%M%S%fZ')}",
                       published_at=now, artifact_sha256=sha256_file(calls_path),
                       model_version=artifact_model_version(calls),
                       calls_path=calls_path, verified=False)


def check_may_archive(db_path, publication: Publication | None) -> str:
    """Raise PublicationRefused unless writing `db_path` with `publication` is allowed."""
    if not is_canonical_archive(db_path):
        return "scratch"
    if publication is None or not publication.verified:
        raise PublicationRefused(
            "REFUSING TO WRITE THE CANONICAL PREDICTION ARCHIVE — it records published "
            "calls only, from a generation whose receipt matched the served dashboard "
            "(scripts/full_workflow.sh: `--published --generation`). For testing, set "
            "BREAKWATER_PREDICTIONS_DB to a scratch path.")
    require_production_branch("archive published calls")
    return "published"


def published_rows(calls: pd.DataFrame, publication: Publication,
                   weeks: int | None = None, current_week: bool | None = None):
    """(rows, start, window_end): the archive rows this publication's calls make — its
    reporting window, from the NY day of publication, weekdays only. One selection, used
    by the writer and by `unrecorded_calls`."""
    published_at = pd.Timestamp(publication.published_at)
    if published_at.tzinfo is None:
        raise ValueError("published_at must be timezone-aware")
    today = published_at.tz_convert(NY_TZ).tz_localize(None).normalize()   # NY calendar day
    try:
        window_start, window_end = resolve_window(publication, weeks, current_week)
    except GenerationError as e:
        raise PublicationRefused(f"REFUSING TO ARCHIVE: {e}") from e
    start = max(window_start, today)

    calls = calls.copy()
    if "is_pending" in calls.columns:
        calls = calls[calls["is_pending"].astype(bool)]
    if (calls["model_version"].astype(str) != publication.model_version).any():
        raise ValueError(f"calls carry a model_version other than the publication's "
                         f"({publication.model_version})")
    calls["earnings_date"] = pd.to_datetime(calls["earnings_date"])
    upcoming = calls[in_work_week_window(calls["earnings_date"], start, window_end).to_numpy()]
    if upcoming.empty:
        return pd.DataFrame(), start, window_end
    snap = pd.DataFrame({
        "prediction_asof_date":    today.date(),
        # run_week = Monday of the week we PUBLISHED; week_start = Monday of the week the
        # company reports. Neither is a key.
        "run_week":                (today - pd.Timedelta(days=today.weekday())).date(),
        "week_start":              (upcoming["earnings_date"]
                                     - pd.to_timedelta(upcoming["earnings_date"].dt.weekday, unit="D")).dt.date,
        "stock":                   upcoming["stock"],
        "earnings_date":           upcoming["earnings_date"].dt.date,
        "tier":                    upcoming["risk_tier"].astype(str),
        "risk_score":              upcoming["risk_score"].astype(float),
        "model_version":           publication.model_version,
        "git_commit":              _get_git_commit(),
        "score_asof_date":         pd.to_datetime(upcoming["score_asof_date"]).dt.date,
        "model_b_hist_mean_abs":   upcoming["model_b_hist_mean_abs"].astype(float),
        "model_b_n_prior":         upcoming["model_b_n_prior"].astype("int64"),
        "ingested_at":             pd.Timestamp.now(),
        "published_at":            published_at,
        "generation_id":           publication.generation_id,
        "artifact_sha256":         publication.artifact_sha256,
    })
    snap["call_sha256"] = snap.apply(call_sha256, axis=1)
    return snap, start, window_end


class ArchiveMismatch(PublicationRefused):
    """The archive holds a row for this publication that does not match what it published
    (or a stored call hash that disagrees with the stored call). Nothing is written or
    overwritten: the row is the evidence."""


_ROW_COLS = (*CALL_FIELDS, "call_sha256", "generation_id", "artifact_sha256", "published_at",
             "revision")


def _rows(con, sql, params) -> list[dict]:
    cur = con.execute(sql, params)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _content_problems(row: dict, expected: dict) -> list[str]:
    """How a stored row's call differs from the expected one: field by field (with the
    canonical formatting of call_sha256), and its stored hash against both."""
    out = [f"{f}: archived {_fmt(row[f])!r}, published {_fmt(expected[f])!r}"
           for f in CALL_FIELDS if _fmt(row[f]) != _fmt(expected[f])]
    if row["call_sha256"] != call_sha256(row):
        out.append("its stored call_sha256 does not hash its own stored fields")
    if row["call_sha256"] != expected["call_sha256"]:
        out.append("its stored call_sha256 is not the published call's")
    return out


def _same_instant(a, b) -> bool:
    if a is None or b is None:
        return False
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    if a.tzinfo is None or b.tzinfo is None:
        return False
    return a.tz_convert("UTC") == b.tz_convert("UTC")


def archive_state(con, expected: dict, publication: Publication) -> tuple[str, object]:
    """Where the archive stands on ONE published call (`expected`: a published_rows row).

      ("this_generation", row)  this generation's row, correct in every respect: content
                                (recomputed from its fields), stored hash, artifact,
                                original published_at
      ("earlier", row)          no row of its own, and the latest verified call published
                                STRICTLY BEFORE this publication is identical (the writer
                                adds nothing for it — the earlier publication stands)
      ("missing", prior|None)   neither: to be written, as revision prior.revision + 1
      ("mismatch", [reasons])   this generation's row is wrong, or an earlier row's stored
                                hash contradicts its own fields — refused, never repaired
    A later publication of the same call never counts (it cannot show this one was
    recorded); legacy rows without published_at, generation and artifact never count.
    """
    key = [expected["stock"], expected["earnings_date"]]
    cols = ", ".join(_ROW_COLS)
    own = _rows(con, f"SELECT {cols} FROM predictions WHERE stock = ? AND earnings_date = ? "
                     "AND generation_id = ?", key + [publication.generation_id])
    if len(own) > 1:
        return "mismatch", [f"{len(own)} rows for this generation"]
    if own:
        row = own[0]
        why = _content_problems(row, expected)
        if row["artifact_sha256"] != publication.artifact_sha256:
            why.append(f"artifact_sha256 {row['artifact_sha256']!r} is not the generation's")
        if not _same_instant(row["published_at"], publication.published_at):
            why.append(f"published_at {row['published_at']} is not the receipt's "
                       f"{publication.published_at.isoformat()}")
        return ("mismatch", why) if why else ("this_generation", row)
    prior = _rows(con, f"""SELECT {cols} FROM predictions
        WHERE stock = ? AND earnings_date = ? AND published_at IS NOT NULL
          AND published_at < ? AND generation_id IS NOT NULL AND artifact_sha256 IS NOT NULL
          AND COALESCE(void_for_track_record, FALSE) = FALSE
        ORDER BY published_at DESC, revision DESC LIMIT 1""",
                  key + [publication.published_at.to_pydatetime()])
    if not prior:
        return "missing", None
    row = prior[0]
    same_fields = call_sha256(row) == expected["call_sha256"]
    same_hash = row["call_sha256"] == expected["call_sha256"]
    if same_fields and same_hash:
        return "earlier", row
    if same_fields != same_hash:
        return "mismatch", [f"the earlier row of generation {row['generation_id']} "
                            "carries a call_sha256 that does not hash its own fields"]
    return "missing", row


def verify_archive(publication: Publication, db_path) -> dict:
    """{"missing": [stocks], "mismatched": [(stock, [reasons])]} for this publication's
    calls against the archive at `db_path` (read-only). Both empty = every published call is
    recorded correctly (archive_state: "this_generation" or "earlier")."""
    snap, _, _ = published_rows(pd.read_parquet(publication.calls_path), publication)
    out = {"missing": [], "mismatched": []}
    if snap.empty:
        return out
    if not os.path.exists(str(db_path)):
        out["missing"] = sorted(snap["stock"])
        return out
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        if not con.execute("SELECT 1 FROM information_schema.tables "
                           "WHERE table_name = 'predictions'").fetchone():
            out["missing"] = sorted(snap["stock"])
            return out
        for row in snap.to_dict("records"):
            state, detail = archive_state(con, row, publication)
            if state == "missing":
                out["missing"].append(row["stock"])
            elif state == "mismatch":
                out["mismatched"].append((row["stock"], detail))
    finally:
        con.close()
    out["missing"].sort()
    return out


def unrecorded_calls(publication: Publication, db_path) -> list[str]:
    """Stocks whose published call is not correctly recorded (missing or mismatched)."""
    v = verify_archive(publication, db_path)
    return sorted(v["missing"] + [s for s, _ in v["mismatched"]])


def archive_calls(calls: pd.DataFrame, db_path: str, publication: Publication,
                  weeks: int | None = None, current_week: bool | None = None) -> dict:
    """Append the publication's calls for its reporting window to `db_path`.
    Returns {"inserted", "unchanged", "retried"}. See the module docstring for the rules.
    `weeks` / `current_week` may only restate a verified publication's frozen window
    (resolve_window refuses a conflict); for a scratch publication they choose it."""
    check_may_archive(db_path, publication)
    snap, start, window_end = published_rows(calls, publication, weeks, current_week)
    counts = {"inserted": 0, "unchanged": 0, "retried": 0}
    if snap.empty:
        print(f"No earnings events between {start.date()} and {window_end.date()} — nothing to archive.")
        return counts

    con = duckdb.connect(str(db_path))
    try:
        create_predictions_table_if_not_exists(con)
        con.execute("BEGIN")
        for row in snap.to_dict("records"):
            state, detail = archive_state(con, row, publication)
            if state == "mismatch":
                raise ArchiveMismatch(
                    f"REFUSING TO ARCHIVE generation {publication.generation_id}: the archive's "
                    f"row for {row['stock']} {row['earnings_date']} does not match the "
                    f"published call — {'; '.join(detail)}. Nothing was written and nothing "
                    "was overwritten; the existing row is the evidence. Investigate it "
                    "before archiving anything else.")
            if state == "this_generation":
                counts["retried"] += 1                       # same generation again, intact
                continue
            if state == "earlier":
                counts["unchanged"] += 1                     # the earlier publication stands
                continue
            # Next revision number for this event (in publication order this is the
            # previous publication's + 1; a generation archived out of order still gets
            # a number of its own).
            row["revision"] = con.execute(
                "SELECT COALESCE(MAX(revision), 0) + 1 FROM predictions WHERE stock = ? "
                "AND earnings_date = ? AND published_at IS NOT NULL",
                [row["stock"], row["earnings_date"]]).fetchone()[0]
            cols = list(row)
            con.execute(f"INSERT INTO predictions ({', '.join(cols)}) VALUES "
                        f"({', '.join('?' for _ in cols)})", [row[c] for c in cols])
            counts["inserted"] += 1
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    print(f"Archived generation {publication.generation_id} → {db_path}: "
          f"{counts['inserted']} new call(s)/revision(s), {counts['unchanged']} unchanged, "
          f"{counts['retried']} already archived (week ending {window_end.date()})")
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record published calls in the prediction archive.")
    ap.add_argument("--published", action="store_true",
                    help="archive the verified generation --generation (canonical archive)")
    ap.add_argument("--generation", help="generation id under output/publication/")
    ap.add_argument("--calls", default=PUBLISHED_CALLS, help="scratch only: the calls parquet")
    # Default None: with --generation the window comes from the manifest; given, these
    # must restate it (a conflict is refused, never applied).
    ap.add_argument("--weeks", type=int, default=None, choices=(1, 2))
    ap.add_argument("--current-week", action="store_const", const=True, default=None)
    a = ap.parse_args(argv)

    db_path = config.PREDICTIONS_DB_PATH
    recovery = {}
    try:
        if a.published or a.generation:
            if not a.generation:
                raise PublicationRefused("--published needs --generation (the verified generation id)")
            publication = load_publication(PUBLICATION_ROOT / a.generation)
            age = (_utcnow() - publication.published_at).total_seconds() / 3600
            if publication.recovered_receipt:
                recovery = {"recovery": True, "recovered_receipt": True,
                            "age_hours_at_archive": round(age, 2)}
                print(f"RECOVERY: generation {a.generation} has a LATE receipt (written after "
                      f"the fact): its published_at {publication.published_at.isoformat()} is "
                      "when it was confirmed live, later than it really went public — the "
                      "conservative direction for the track record.")
            elif age > MAX_PUBLICATION_AGE_HOURS:
                recovery = {"recovery": True, "age_hours_at_archive": round(age, 2)}
                print(f"RECOVERY: generation {a.generation} went live {age:.1f}h ago "
                      f"(published_at {publication.published_at.isoformat()}). Recording what "
                      "was public then — original publication time, generation, calls and "
                      "reporting window kept; nothing is published or mailed by this step.")
        else:
            if not os.path.exists(a.calls):
                print(f"{a.calls} not found — run the pipeline first.", file=sys.stderr)
                return 1
            publication = scratch_publication(a.calls)
        mode = check_may_archive(db_path, publication)
        window = resolve_window(publication, a.weeks, a.current_week)
    except (PublicationRefused, GenerationError) as e:
        print(f"\n{e}\n", file=sys.stderr)
        return 3
    print(f"Archive mode: {mode} ({db_path}); reporting window "
          f"{window[0].date()}..{window[1].date()}")
    try:
        counts = archive_calls(pd.read_parquet(publication.calls_path), db_path, publication,
                               weeks=a.weeks, current_week=a.current_week)
    except ArchiveMismatch as e:
        print(f"\n{e}\n", file=sys.stderr)
        return 3
    if mode == "published":
        mark_archived(PUBLICATION_ROOT / publication.generation_id,
                      {**counts, **recovery, "published_at": publication.published_at.isoformat(),
                       "artifact_sha256": publication.artifact_sha256,
                       "reporting_window": publication.window})
    return 0


if __name__ == "__main__":
    sys.exit(main())
