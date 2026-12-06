"""Archival recovery of old publications, and the reporting window frozen once per
publication (Group A, 2026-12-03).

1. Recovery. `publishing.archive_calls` used to refuse a verified generation older than 24 h,
   while `publishing.generation check-live` refuses to replace a live generation that was
   never archived: an archive failure not retried within a day deadlocked publication.
   Archiving records what WAS public, so it now has no age limit — and keeps every original
   fact (published_at, generation, artifact, calls, window). The digest keeps its 24 h
   limit: mailing an old generation would present old calls as this week's.

2. The window. The archive took the week from the New York date of publication; the digest
   recomputed it from the host's `date.today()` whenever it ran. A Monday publication
   mailed on Tuesday (or from a host already in Tuesday) covered NEXT week while the archive
   recorded THIS week. The window is now decided once, at build, frozen in the manifest
   (bound to the receipt by hash), and both consumers read it from there.

Every scenario runs on a fixed calendar: a publication built on Monday 2026-11-30 at
14:00 New York time. Clocks are pinned; the canonical archive's hash is asserted unchanged.

Run with:  pytest testing/test_publication_recovery.py -v
"""
import email
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from email.header import decode_header, make_header
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import duckdb
import numpy as np
import pandas as pd
import pytest

import config
import publishing.archive_calls as AC
import publishing.generation as G
import publishing.guard as guard
from utilities.data_utilities import work_week_window
from utilities.db_utilities import read_track_record

REPO = Path(__file__).resolve().parents[1]
CANONICAL = REPO / "db" / "predictions.duckdb"
NY = "America/New_York"

MONDAY_2PM_NY = pd.Timestamp("2026-11-30 14:00", tz=NY).tz_convert("UTC")
THIS_WEEK = (pd.Timestamp("2026-11-30"), pd.Timestamp("2026-12-04"))
NEXT_WEEK = (pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-11"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def canonical_untouched():
    before = _sha(CANONICAL) if CANONICAL.exists() else None
    yield
    after = _sha(CANONICAL) if CANONICAL.exists() else None
    assert before == after, "a test modified db/predictions.duckdb"


def _calls():
    """Pending calls around the week of Monday 2026-11-30."""
    rows = [  # stock, earnings_date, tier, score, n_prior
        ("FFF", "2026-11-27", "High Alert", 95.0, 30),   # the Friday BEFORE: already reported
        ("AAA", "2026-11-30", "High Alert", 93.0, 30),   # Monday: the publication day itself
        ("BBB", "2026-12-01", "Elevated", 85.0, 30),
        ("UUU", "2026-12-02", "Unscored", np.nan, 5),
        ("CCC", "2026-12-03", "Normal", 40.0, 30),
        ("EEE", "2026-12-05", "High Alert", 97.0, 30),   # a Saturday: bad data, never a call
        ("NXT", "2026-12-08", "High Alert", 91.0, 30),   # the following week
    ]
    df = pd.DataFrame(rows, columns=["stock", "earnings_date", "risk_tier", "risk_score",
                                     "model_b_n_prior"])
    df["earnings_date"] = pd.to_datetime(df["earnings_date"])
    df["model_b_hist_mean_abs"] = df["risk_score"].fillna(50.0) / 1000
    df["score_asof_date"] = pd.Timestamp("2026-11-27")
    df["model_version"] = "0.4.0"
    df["sector"] = "Technology"
    return df


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A stand-in canonical archive on master, a publication root, and a builder for
    generations at chosen instants."""
    canon = tmp_path / "canonical.duckdb"
    monkeypatch.setattr(guard, "CANONICAL_PREDICTIONS_DB", canon)
    monkeypatch.setattr(config, "PREDICTIONS_DB_PATH", str(canon))
    monkeypatch.setattr(guard, "current_branch", lambda repo=None: "master")
    root = tmp_path / "publication"
    monkeypatch.setattr(G, "PUBLICATION_ROOT", root)
    monkeypatch.setattr(AC, "PUBLICATION_ROOT", root)
    out = tmp_path / "output"; out.mkdir()
    reports = tmp_path / "reports"; reports.mkdir()
    for s in ("AAA", "BBB"):
        (reports / f"{s}_report.pdf").write_bytes(f"%PDF {s}".encode())
    _calls().to_parquet(out / G.CALLS_FILE)
    pd.DataFrame({"stock": ["AAA"], "earnings_date": [pd.Timestamp("2026-08-01")]}).to_parquet(
        out / G.HISTORY_FILE)

    def build(built_at=MONDAY_2PM_NY, receipt_at=None, weeks=1, current_week=False):
        m = G.build_generation(src_dir=out, root=root, now=built_at.to_pydatetime(),
                               reports_dir=reports, weeks=weeks, current_week=current_week)
        gen = m["generation_id"]
        if receipt_at is not False:
            at = (receipt_at if receipt_at is not None else built_at + pd.Timedelta(minutes=5))
            G.write_receipt(root / gen, gen, m["files"][G.CALLS_FILE]["sha256"],
                            now=at.to_pydatetime())
        return root / gen

    return canon, root, build


def _archive(monkeypatch, gen_dir, at, *args):
    monkeypatch.setattr(AC, "_utcnow", lambda: at)
    return AC.main(["--published", "--generation", gen_dir.name, *args])


def _rows(db):
    if not Path(db).exists():
        return pd.DataFrame(columns=["stock"])
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute("SELECT * FROM predictions ORDER BY stock, published_at").df()
    finally:
        con.close()


@pytest.fixture
def mailer(monkeypatch, tmp_path):
    """Real-send digest on master with a fake SMTP; returns (dg, sent, send(gen, at, **kw))."""
    import cron.cron_weekly_digest as dg
    subs = tmp_path / "subs.txt"; subs.write_text("someone@example.com\n")
    monkeypatch.setattr(dg, "SUBSCRIBERS", str(subs))
    monkeypatch.setattr(dg, "SMTP_USER", "u"); monkeypatch.setattr(dg, "SMTP_PASS", "p")
    sent = []

    class FakeSMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def starttls(self): pass
        def login(self, *a): pass
        def sendmail(self, frm, to, msg): sent.append(msg)
    monkeypatch.setattr(dg.smtplib, "SMTP", FakeSMTP)

    def send(gen_dir, at, **kw):
        monkeypatch.setattr(dg, "_utcnow", lambda: at)
        dg.run_weekly_digest(generation=gen_dir.name, **kw)
        return _mail(sent[-1])
    return dg, sent, send


def _mail(raw):
    """(subject, html, attachment names) of a sent message."""
    msg = email.message_from_string(raw)
    html, files = "", []
    for part in msg.walk():
        if part.get_content_type() == "text/html":
            html = part.get_payload(decode=True).decode()
        elif part.get_filename():
            files.append(part.get_filename())
    return str(make_header(decode_header(msg["Subject"]))), html, sorted(files)


def _flagged(html):
    return sorted(s for s in ("FFF", "AAA", "BBB", "CCC", "EEE", "NXT")
                  if f"<strong>{s}</strong>" in html)


# ── 1. Recovery of verified publications older than 24 hours ──────────────────

@pytest.mark.parametrize("late", [pd.Timedelta(hours=25), pd.Timedelta(days=7)])
def test_a_verified_generation_is_archived_late(env, monkeypatch, late):
    canon, _, build = env
    gen = build()
    pub = G.load_publication(gen)
    assert _archive(monkeypatch, gen, pub.published_at + late) == 0
    rows = _rows(canon)
    assert sorted(rows["stock"]) == ["AAA", "BBB", "CCC", "UUU"]
    archived = json.loads((gen / G.ARCHIVED).read_text())
    assert archived["recovery"] is True and archived["inserted"] == 4
    assert archived["reporting_window"]["start"] == "2026-11-30"


def test_repeated_recovery_adds_nothing(env, monkeypatch):
    canon, _, build = env
    gen = build()
    at = MONDAY_2PM_NY + pd.Timedelta(days=7)
    assert _archive(monkeypatch, gen, at) == 0
    first = _rows(canon)
    assert _archive(monkeypatch, gen, at + pd.Timedelta(days=1)) == 0
    pd.testing.assert_frame_equal(first, _rows(canon))
    assert json.loads((gen / G.ARCHIVED).read_text())["retried"] == len(first)


def test_recovery_keeps_the_original_publication_time_and_identity(env, monkeypatch):
    canon, _, build = env
    gen = build()
    pub = G.load_publication(gen)
    _archive(monkeypatch, gen, pub.published_at + pd.Timedelta(days=7))
    rows = _rows(canon)
    assert (pd.to_datetime(rows["published_at"], utc=True) == pub.published_at).all()
    assert (rows["generation_id"] == gen.name).all()
    assert (rows["artifact_sha256"] == pub.artifact_sha256).all()
    assert (pd.to_datetime(rows["prediction_asof_date"]) == pd.Timestamp("2026-11-30")).all()
    published = _calls().set_index("stock")
    for r in rows.itertuples():
        assert r.tier == published.at[r.stock, "risk_tier"]
        assert r.model_b_hist_mean_abs == published.at[r.stock, "model_b_hist_mean_abs"]


def _write_json(path, obj):
    path.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)


@pytest.mark.parametrize("damage", [
    "no receipt", "receipt not json", "receipt for another generation",
    "receipt for other bytes", "receipt without published_at", "naive published_at",
    "receipt without manifest hash", "manifest edited after receipt", "calls altered",
    "report altered", "manifest missing"])
def test_damaged_publications_stay_refused_however_late(env, monkeypatch, damage, capsys):
    canon, _, build = env
    gen = build()
    rec = json.loads((gen / G.RECEIPT).read_text())
    man = json.loads((gen / G.MANIFEST).read_text())
    if damage == "no receipt":
        (gen / G.RECEIPT).unlink()
    elif damage == "receipt not json":
        _write_json(gen / G.RECEIPT, "{not json")
    elif damage == "receipt for another generation":
        _write_json(gen / G.RECEIPT, {**rec, "generation_id": "other"})
    elif damage == "receipt for other bytes":
        _write_json(gen / G.RECEIPT, {**rec, "served_calls_sha256": "0" * 64})
    elif damage == "receipt without published_at":
        _write_json(gen / G.RECEIPT, {k: v for k, v in rec.items() if k != "published_at"})
    elif damage == "naive published_at":
        _write_json(gen / G.RECEIPT, {**rec, "published_at": "2026-11-30T19:05:00"})
    elif damage == "receipt without manifest hash":
        _write_json(gen / G.RECEIPT, {k: v for k, v in rec.items() if k != "manifest_sha256"})
    elif damage == "manifest edited after receipt":
        man["reporting_window"] = G.make_reporting_window("2026-12-07")
        _write_json(gen / G.MANIFEST, man)
    elif damage == "calls altered":
        c = pd.read_parquet(gen / G.CALLS_FILE); c["risk_tier"] = "Normal"; c.to_parquet(gen / G.CALLS_FILE)
    elif damage == "report altered":
        (gen / G.REPORTS / "AAA_report.pdf").write_bytes(b"%PDF tampered")
    elif damage == "manifest missing":
        (gen / G.MANIFEST).unlink()
    assert _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(days=7)) == 3
    assert not canon.exists() and not (gen / G.ARCHIVED).exists()


def test_a_generation_without_a_frozen_window_is_refused_not_given_today_s(env, monkeypatch, mailer):
    """A generation built before windows were frozen: its week is unknowable, so neither
    the archive nor the digest falls back to the week of the day it is retried."""
    canon, _, build = env
    dg, sent, send = mailer
    gen = build(receipt_at=False)
    man = json.loads((gen / G.MANIFEST).read_text())
    del man["reporting_window"]
    (gen / G.MANIFEST).write_text(json.dumps(man))
    G.write_receipt(gen, gen.name, man["files"][G.CALLS_FILE]["sha256"],
                    now=(MONDAY_2PM_NY + pd.Timedelta(minutes=5)).to_pydatetime())
    with pytest.raises(G.GenerationError, match="no reporting window"):
        G.load_publication(gen)
    assert _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(hours=1)) == 3
    with pytest.raises(guard.PublicationRefused, match="no reporting window"):
        send(gen, MONDAY_2PM_NY + pd.Timedelta(hours=1))
    assert not canon.exists() and sent == []


def _announcements():
    """AAA announced before the Monday publication (BMO 07:00); the rest after it."""
    return pd.DataFrame({
        "stock": ["AAA", "BBB", "CCC", "UUU", "FFF"],
        "earnings_date": pd.to_datetime(["2026-11-30", "2026-12-01", "2026-12-03",
                                         "2026-12-02", "2026-11-27"]),
        "announce_ts_ny": pd.to_datetime(["2026-11-30 07:00", "2026-12-01 16:05",
                                          "2026-12-03 16:05", "2026-12-02 07:00",
                                          "2026-11-27 07:00"]),
        "announce_ts_observed_at": pd.to_datetime(["2026-11-30 08:00", "2026-12-02 06:00",
                                                   "2026-12-04 06:00", "2026-12-02 08:00",
                                                   "2026-11-27 08:00"]),
    })


def _track_record(db):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return sorted(read_track_record(con, _announcements())["stock"])
    finally:
        con.close()


def test_late_recovery_cannot_make_an_ineligible_call_eligible(env, monkeypatch):
    """Archived on time or a week late, the track record is the same: AAA was published
    after its BMO announcement and FFF had reported before publication."""
    canon, _, build = env
    gen = build()
    _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(days=7))
    late = _track_record(canon)
    assert "AAA" not in late and "FFF" not in late
    assert late == ["BBB", "CCC", "UUU"]                   # published before their announcements
    canon.unlink()
    _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(minutes=10))
    assert _track_record(canon) == late


def test_a_receipt_written_late_moves_publication_forward_never_back(env, monkeypatch):
    """The run died before its read-back; the generation is receipted on Wednesday. Its
    publication time is Wednesday's (never backdated), so Monday-Tuesday events — already
    reported by then — are not archived, and nothing reported before Wednesday is eligible."""
    canon, _, build = env
    wednesday = pd.Timestamp("2026-12-02 10:00", tz=NY).tz_convert("UTC")
    gen = build(receipt_at=wednesday)
    assert G.load_publication(gen).published_at == wednesday
    _archive(monkeypatch, gen, wednesday + pd.Timedelta(days=6))
    assert sorted(_rows(canon)["stock"]) == ["CCC", "UUU"]
    assert _track_record(canon) == ["CCC"]                 # UUU announced 07:00 Wednesday


def test_an_old_generation_is_never_mailed_as_this_week_s_digest(env, mailer):
    _, _, build = env
    dg, sent, send = mailer
    gen = build()
    for late in (pd.Timedelta(hours=25), pd.Timedelta(days=7)):
        with pytest.raises(guard.PublicationRefused, match="went live"):
            send(gen, MONDAY_2PM_NY + late)
    assert sent == []


@pytest.mark.parametrize("branch", ["methodology-rebuild", "HEAD"])
def test_recovery_is_still_master_only(env, monkeypatch, branch, capsys):
    canon, _, build = env
    gen = build()
    monkeypatch.setattr(guard, "current_branch", lambda repo=None: branch)
    assert _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(days=7)) == 3
    assert f"current branch: {branch}" in capsys.readouterr().err
    assert not canon.exists()


def test_recovery_still_needs_a_verified_generation_for_the_canonical_archive(env, monkeypatch):
    canon, _, build = env
    gen = build()
    unverified = AC.scratch_publication(gen / G.CALLS_FILE)
    with pytest.raises(guard.PublicationRefused):
        AC.archive_calls(pd.read_parquet(gen / G.CALLS_FILE), str(canon), unverified)
    assert AC.main(["--calls", str(gen / G.CALLS_FILE)]) == 3
    assert not canon.exists()


def test_check_live_can_always_be_cleared_by_archiving_the_same_generation(env, monkeypatch):
    """The deadlock: live generation receipted, archive failed, a week passes."""
    _, _, build = env
    gen = build()
    assert G.main(["check-live", gen.name]) == 5
    assert _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(days=7)) == 0
    assert G.main(["check-live", gen.name]) == 0


# ── 2. The reporting window, frozen once per publication ───────────────────────

def test_monday_publication_archives_and_mails_this_week(env, monkeypatch, mailer):
    canon, _, build = env
    _, _, send = mailer
    gen = build()
    w = json.loads((gen / G.MANIFEST).read_text())["reporting_window"]
    assert (w["start"], w["end"], w["decided_on_ny"]) == ("2026-11-30", "2026-12-04", "2026-11-30")
    _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(minutes=10))
    subject, html, files = send(gen, MONDAY_2PM_NY + pd.Timedelta(minutes=11))
    assert "Nov 30 – Dec 04, 2026" in subject and "Nov 30 – Dec 04, 2026" in html
    assert sorted(_rows(canon)["stock"]) == ["AAA", "BBB", "CCC", "UUU"]
    assert _flagged(html) == ["AAA", "BBB"] and files == ["AAA_report.pdf", "BBB_report.pdf"]
    assert "Not ranked this week:</strong> UUU" in html


def test_a_tuesday_email_retry_mails_monday_s_week(env, mailer):
    """The defect: on Tuesday the old digest recomputed the window from that day (next
    week: only NXT), while the archive had recorded this week."""
    _, _, build = env
    _, _, send = mailer
    gen = build()
    tuesday = pd.Timestamp("2026-12-01 09:00", tz=NY).tz_convert("UTC")
    subject, html, _ = send(gen, tuesday)
    assert "Nov 30 – Dec 04, 2026" in subject
    assert _flagged(html) == ["AAA", "BBB"] and "NXT" not in html
    assert work_week_window(today=pd.Timestamp("2026-12-01")) == NEXT_WEEK   # what a recompute gives


def test_archival_recovery_the_following_week_records_the_original_week(env, monkeypatch):
    canon, _, build = env
    gen = build()
    following_monday = pd.Timestamp("2026-12-07 14:00", tz=NY).tz_convert("UTC")
    _archive(monkeypatch, gen, following_monday)
    rows = _rows(canon)
    assert sorted(rows["stock"]) == ["AAA", "BBB", "CCC", "UUU"] and "NXT" not in set(rows["stock"])


@pytest.fixture
def zurich_host(monkeypatch):
    """This process as a host in Zurich at 20:30 New York time on Monday 2026-11-30, i.e.
    02:30 on TUESDAY local time."""
    instant = pd.Timestamp("2026-11-30 20:30", tz=NY)
    monkeypatch.setenv("TZ", "Europe/Zurich"); time.tzset()
    monkeypatch.setattr(time, "time", lambda: instant.timestamp())     # date.today() reads it
    import utilities.time_utilities as T
    monkeypatch.setattr(T, "now_ny", lambda: instant.tz_localize(None).to_pydatetime())
    yield instant.tz_convert("UTC")
    monkeypatch.undo(); time.tzset()


def test_monday_in_new_york_is_monday_even_when_the_host_is_already_in_tuesday(env, monkeypatch, mailer, zurich_host):
    from datetime import date
    canon, _, build = env
    dg, _, send = mailer
    assert date.today() == date(2026, 12, 1)                             # the host says Tuesday
    assert work_week_window(today=date.today()) == NEXT_WEEK             # the old digest's week
    assert work_week_window() == THIS_WEEK                               # default is NY's date
    assert dg._window() == THIS_WEEK                                     # the local preview too
    gen = build(built_at=zurich_host)
    assert json.loads((gen / G.MANIFEST).read_text())["reporting_window"]["start"] == "2026-11-30"
    _archive(monkeypatch, gen, zurich_host + pd.Timedelta(minutes=10))
    subject, html, _ = send(gen, zurich_host + pd.Timedelta(minutes=11))
    assert sorted(_rows(canon)["stock"]) == ["AAA", "BBB", "CCC", "UUU"]
    assert "Nov 30 – Dec 04, 2026" in subject and _flagged(html) == ["AAA", "BBB"]


@pytest.mark.parametrize("host_tz", ["America/New_York", "UTC", "Europe/Zurich",
                                     "Pacific/Kiritimati", "Pacific/Honolulu"])
def test_the_default_window_is_identical_on_every_host(host_tz):
    """Kiritimati (UTC+14) and Honolulu (UTC-10) are always on different calendar dates;
    the default window must not care."""
    code = ("from utilities.data_utilities import work_week_window as w; "
            "from utilities.time_utilities import today_ny as t; "
            "import pandas as pd; s, e = w(); print(s.date(), e.date(), w(today=pd.Timestamp(t())) == (s, e))")
    out = subprocess.check_output([sys.executable, "-c", code], cwd=REPO, text=True,
                                  env={**os.environ, "TZ": host_tz}).split()
    ny = subprocess.check_output([sys.executable, "-c", code], cwd=REPO, text=True,
                                 env={**os.environ, "TZ": "America/New_York"}).split()
    assert out[2] == "True" and out[:2] == ny[:2]


def test_current_week_override_is_frozen_at_build(env, monkeypatch, mailer):
    canon, _, build = env
    _, _, send = mailer
    wednesday = pd.Timestamp("2026-12-02 10:00", tz=NY).tz_convert("UTC")
    default = build(built_at=wednesday)
    assert json.loads((default / G.MANIFEST).read_text())["reporting_window"]["start"] == "2026-12-07"
    gen = build(built_at=wednesday + pd.Timedelta(seconds=1), current_week=True)
    w = json.loads((gen / G.MANIFEST).read_text())["reporting_window"]
    assert (w["start"], w["end"], w["current_week"]) == ("2026-11-30", "2026-12-04", True)
    _archive(monkeypatch, gen, wednesday + pd.Timedelta(hours=1))
    assert sorted(_rows(canon)["stock"]) == ["CCC", "UUU"]               # not before Wednesday
    subject, html, _ = send(gen, wednesday + pd.Timedelta(hours=1))      # whole week mailed
    assert "Nov 30 – Dec 04, 2026" in subject and _flagged(html) == ["AAA", "BBB"]


def test_two_week_override_is_frozen_at_build(env, monkeypatch, mailer):
    canon, _, build = env
    _, _, send = mailer
    gen = build(weeks=2)
    w = json.loads((gen / G.MANIFEST).read_text())["reporting_window"]
    assert (w["start"], w["end"], w["weeks"]) == ("2026-11-30", "2026-12-11", 2)
    _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(minutes=10))
    # EEE (Saturday Dec 5) lies INSIDE the two-week bounds and is still excluded — before
    # 2026-12-03 both consumers filtered on the bounds alone and published it.
    assert sorted(_rows(canon)["stock"]) == ["AAA", "BBB", "CCC", "NXT", "UUU"]
    subject, html, _ = send(gen, pd.Timestamp("2026-12-01 09:00", tz=NY).tz_convert("UTC"))
    assert "Nov 30 – Dec 11, 2026" in subject and _flagged(html) == ["AAA", "BBB", "NXT"]
    assert "EEE" not in html


@pytest.mark.parametrize("args, ok", [
    ([], True),
    (["--weeks", "1"], True),
    (["--current-week"], True),                  # Monday: the current week IS the window
    (["--weeks", "2"], False),
    (["--weeks", "2", "--current-week"], False),
])
def test_retry_options_may_restate_the_frozen_window_but_never_change_it(env, monkeypatch, capsys, args, ok):
    canon, _, build = env
    gen = build()
    rc = _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(days=1), *args)
    assert rc == (0 if ok else 3)
    if not ok:
        assert "never changed on a retry" in capsys.readouterr().err
        assert not canon.exists()


def test_a_digest_retry_cannot_change_the_frozen_window(env, mailer):
    _, _, build = env
    _, sent, send = mailer
    wednesday = pd.Timestamp("2026-12-02 10:00", tz=NY).tz_convert("UTC")
    gen = build(built_at=wednesday)                                       # next week (Dec 7-11)
    with pytest.raises(guard.PublicationRefused, match="never changed on a retry"):
        send(gen, wednesday + pd.Timedelta(hours=1), current_week=True)   # would be Nov 30-Dec 4
    with pytest.raises(guard.PublicationRefused, match="never changed on a retry"):
        send(gen, wednesday + pd.Timedelta(hours=1), weeks=2)
    assert sent == []
    subject, html, _ = send(gen, wednesday + pd.Timedelta(hours=1), weeks=1)
    assert "Dec 07 – Dec 11, 2026" in subject and _flagged(html) == ["NXT"]


def test_weekend_and_out_of_window_dates_are_never_archived_or_mailed(env, monkeypatch, mailer):
    canon, _, build = env
    _, _, send = mailer
    gen = build()
    _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(minutes=10))
    subject, html, _ = send(gen, MONDAY_2PM_NY + pd.Timedelta(minutes=11))
    archived = set(_rows(canon)["stock"])
    assert not archived & {"EEE", "FFF", "NXT"}
    assert "EEE" not in html and "FFF" not in html and "NXT" not in html


def test_archive_and_digest_select_the_same_events_from_one_publication(env, monkeypatch, mailer):
    """Flagged rows mailed == High Alert/Elevated rows archived; the 'not ranked' notice
    names exactly the Unscored rows archived — on Monday and on a Tuesday retry."""
    canon, _, build = env
    _, _, send = mailer
    gen = build()
    _archive(monkeypatch, gen, MONDAY_2PM_NY + pd.Timedelta(minutes=10))
    rows = _rows(canon)
    for at in (MONDAY_2PM_NY + pd.Timedelta(minutes=11),
               pd.Timestamp("2026-12-01 09:00", tz=NY).tz_convert("UTC")):
        _, html, _ = send(gen, at)
        assert _flagged(html) == sorted(rows.loc[rows["tier"].isin(["High Alert", "Elevated"]), "stock"])
        unscored = sorted(rows.loc[rows["tier"] == "Unscored", "stock"])
        assert f"Not ranked this week:</strong> {', '.join(unscored)}" in html


def test_resolve_window_is_the_one_work_week_rule():
    """No second implementation: every frozen window is work_week_window on its own date."""
    for day in pd.date_range("2026-11-28", "2026-12-08"):
        for weeks in (1, 2):
            for cw in (False, True):
                w = G.make_reporting_window(day, weeks, cw)
                assert G.window_bounds(w) == work_week_window(today=day, weeks=weeks, current_week=cw)
                assert G.check_reporting_window({"generation_id": "g", "reporting_window": w}) == w
    bad = {**G.make_reporting_window("2026-11-30"), "end": "2026-12-06"}
    with pytest.raises(G.GenerationError):
        G.check_reporting_window({"generation_id": "g", "reporting_window": bad})
