"""A published call counts as recorded only if the archive PROVES it (2026-12-06).

`unrecorded_calls` used to accept any row for the event with `generation_id = ?` OR
`call_sha256 = ?`. So a row of this generation whose tier, score, artifact or
published_at had been changed still counted, and so did a row from a LATER publication
of the same call — which cannot show that this one was recorded. The writer, on a
retry, saw "a row for this generation exists" and reported success without looking at it.

Now (publishing.archive_calls.archive_state) a call is recorded only by
  * this generation's own row, with its call re-hashed from its stored fields
    (CALL_FIELDS / call_sha256 — the stored hash is checked, not trusted), the stored hash,
    the generation's artifact_sha256 and the receipt's published_at all matching; or
  * an identical call published STRICTLY EARLIER, with published_at, generation and
    artifact provenance (the writer deliberately adds nothing for it).
A row that is there but wrong is a MISMATCH: the writer refuses (exit 3, nothing written,
nothing overwritten) and check-live refuses to replace the generation.

Fixed calendar (test_publication_recovery): built Monday 2026-11-30 14:00 New York.

Run with:  pytest testing/test_archive_verification.py -v
"""
import json

import duckdb
import pandas as pd
import pytest

import publishing.archive_calls as AC
import publishing.generation as G
from publishing.archive_calls import call_sha256, verify_archive
from testing.test_publication_recovery import (MONDAY_2PM_NY, _archive, _calls, _rows,  # noqa: F401
                                               canonical_untouched, env)

LIVE_AT = MONDAY_2PM_NY + pd.Timedelta(minutes=5)
LATER = MONDAY_2PM_NY + pd.Timedelta(hours=2)


def _pub(gen):
    return G.load_publication(gen)


def _edit(db, sql, params=()):
    con = duckdb.connect(str(db))
    try:
        con.execute(sql, list(params))
    finally:
        con.close()


def _verify(canon, gen):
    return verify_archive(_pub(gen), canon)


def _clean(v):
    return v == {"missing": [], "mismatched": []}


def _published(env, monkeypatch, at=LIVE_AT, built=MONDAY_2PM_NY):
    canon, root, build = env
    gen = build(built_at=built, receipt_at=at)
    assert _archive(monkeypatch, gen, at + pd.Timedelta(minutes=1)) == 0
    return gen


def _change_calls(tmp_path, **changes):
    """Rewrite the pipeline's output calls (what the next generation freezes)."""
    df = _calls()
    for stock, (col, value) in changes.items():
        df.loc[df["stock"] == stock, col] = value
    df.to_parquet(tmp_path / "output" / G.CALLS_FILE)


# ── this generation's own rows ─────────────────────────────────────────────────

def test_a_correctly_archived_generation_verifies(env, monkeypatch):
    canon, _, _ = env
    gen = _published(env, monkeypatch)
    assert _clean(_verify(canon, gen))
    assert AC.unrecorded_calls(_pub(gen), canon) == []


def test_changed_prediction_values_with_a_consistent_hash_fail(env, monkeypatch):
    """Somebody rewrote AAA's tier AND recomputed its hash: self-consistent, not published."""
    canon, _, _ = env
    gen = _published(env, monkeypatch)
    row = _rows(canon).set_index("stock").loc["AAA"].to_dict() | {"stock": "AAA"}
    row["tier"] = "Normal"
    _edit(canon, "UPDATE predictions SET tier = 'Normal', call_sha256 = ? WHERE stock = 'AAA'",
          [call_sha256(row)])
    v = _verify(canon, gen)
    assert [s for s, _ in v["mismatched"]] == ["AAA"]
    assert "tier: archived 'Normal', published 'High Alert'" in v["mismatched"][0][1][0]


def test_corrupted_fields_under_the_original_hash_fail(env, monkeypatch):
    """The stored hash is still the published one; the fields under it are not."""
    canon, _, _ = env
    gen = _published(env, monkeypatch)
    _edit(canon, "UPDATE predictions SET risk_score = 12.0 WHERE stock = 'BBB'")
    v = _verify(canon, gen)
    assert [s for s, _ in v["mismatched"]] == ["BBB"]
    assert any("does not hash its own stored fields" in r for r in v["mismatched"][0][1])


def test_a_wrong_published_at_fails(env, monkeypatch):
    canon, _, _ = env
    gen = _published(env, monkeypatch)
    _edit(canon, "UPDATE predictions SET published_at = published_at - INTERVAL 1 DAY "
                 "WHERE stock = 'CCC'")
    v = _verify(canon, gen)
    assert [s for s, _ in v["mismatched"]] == ["CCC"]
    assert "published_at" in v["mismatched"][0][1][0]


def test_a_wrong_artifact_fails(env, monkeypatch):
    canon, _, _ = env
    gen = _published(env, monkeypatch)
    _edit(canon, "UPDATE predictions SET artifact_sha256 = ? WHERE stock = 'AAA'", ["0" * 64])
    v = _verify(canon, gen)
    assert [s for s, _ in v["mismatched"]] == ["AAA"]
    assert "artifact_sha256" in v["mismatched"][0][1][0]


def test_an_intact_retry_adds_nothing_and_succeeds(env, monkeypatch):
    canon, _, _ = env
    gen = _published(env, monkeypatch)
    before = _rows(canon)
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(hours=3)) == 0
    pd.testing.assert_frame_equal(before, _rows(canon))
    assert json.loads((gen / G.ARCHIVED).read_text())["retried"] == len(before)


def test_a_retry_over_a_corrupted_row_refuses_and_overwrites_nothing(env, monkeypatch, capsys):
    canon, root, _ = env
    gen = _published(env, monkeypatch)
    _edit(canon, "UPDATE predictions SET risk_score = 12.0 WHERE stock = 'BBB'")
    (gen / G.ARCHIVED).unlink()                      # as if the first archive step died
    before = _rows(canon)
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(hours=3)) == 3
    err = capsys.readouterr().err
    assert "REFUSING TO ARCHIVE" in err and "BBB" in err and "risk_score" in err
    pd.testing.assert_frame_equal(before, _rows(canon))          # evidence untouched
    assert not (gen / G.ARCHIVED).exists()                       # not marked archived


def test_a_live_generation_with_a_corrupted_archive_row_is_not_replaced(env, monkeypatch, capsys):
    canon, root, _ = env
    gen = _published(env, monkeypatch)
    _edit(canon, "UPDATE predictions SET tier = 'Normal' WHERE stock = 'AAA'")
    assert G.check_live(gen.name, root=root, db_path=canon) == 5
    err = capsys.readouterr().err
    assert "do not match its published calls" in err and "AAA" in err


# ── an identical call published elsewhere ──────────────────────────────────────

def test_an_identical_call_published_earlier_satisfies_the_later_generation(env, monkeypatch):
    canon, _, build = env
    first = _published(env, monkeypatch)
    second = build(built_at=LATER, receipt_at=LATER + pd.Timedelta(minutes=5))
    assert _archive(monkeypatch, second, LATER + pd.Timedelta(minutes=6)) == 0
    assert json.loads((second / G.ARCHIVED).read_text())["inserted"] == 0   # nothing added
    assert (_rows(canon)["generation_id"] == first.name).all()
    assert _clean(_verify(canon, second))


def test_an_identical_call_published_later_does_not_prove_the_earlier_one(env, monkeypatch):
    canon, _, build = env
    first = build(receipt_at=LIVE_AT)                               # 14:05, never archived
    second = build(built_at=LATER, receipt_at=LATER + pd.Timedelta(minutes=5))
    assert _archive(monkeypatch, second, LATER + pd.Timedelta(minutes=6)) == 0
    v = _verify(canon, first)
    assert v["missing"] and not v["mismatched"]      # was: "recorded" via the later hash
    # archiving the earlier generation now records it, with its own time and a revision
    # number of its own; the track record takes the earliest publication
    assert _archive(monkeypatch, first, LATER + pd.Timedelta(minutes=10)) == 0
    assert _clean(_verify(canon, first)) and _clean(_verify(canon, second))
    aaa = _rows(canon).query("stock == 'AAA'").sort_values("published_at")
    assert list(aaa["generation_id"]) == [first.name, second.name]
    assert aaa["revision"].is_unique


def test_a_legacy_row_without_provenance_does_not_count(env, monkeypatch):
    canon, _, build = env
    gen = build(receipt_at=LIVE_AT)
    other = _published(env, monkeypatch, at=LATER, built=LATER - pd.Timedelta(minutes=5))
    # the same call, stripped back to what a pre-generation row carries
    _edit(canon, "UPDATE predictions SET published_at = NULL, generation_id = NULL, "
                 "artifact_sha256 = NULL WHERE generation_id = ?", [other.name])
    v = _verify(canon, gen)
    assert sorted(v["missing"]) == sorted(_rows(canon)["stock"])
    # with an earlier timestamp but no generation/artifact it still does not count
    _edit(canon, "UPDATE predictions SET published_at = TIMESTAMPTZ '2026-11-01 12:00:00+00'")
    assert sorted(_verify(canon, gen)["missing"]) == sorted(_rows(canon)["stock"])


def test_a_changed_call_is_a_separate_revision(env, monkeypatch, tmp_path):
    canon, _, build = env
    first = _published(env, monkeypatch)
    _change_calls(tmp_path, AAA=("risk_tier", "Elevated"))
    second = build(built_at=LATER, receipt_at=LATER + pd.Timedelta(minutes=5))
    assert _archive(monkeypatch, second, LATER + pd.Timedelta(minutes=6)) == 0
    aaa = _rows(canon).query("stock == 'AAA'").sort_values("published_at")
    assert list(aaa["tier"]) == ["High Alert", "Elevated"]
    assert list(aaa["revision"]) == [1, 2]
    assert list(aaa["generation_id"]) == [first.name, second.name]
    assert _clean(_verify(canon, first)) and _clean(_verify(canon, second))


def test_a_late_recovery_keeps_the_original_publication_time(env, monkeypatch):
    canon, _, build = env
    gen = build(receipt_at=LIVE_AT)
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(days=9)) == 0
    rows = _rows(canon)
    assert (pd.to_datetime(rows["published_at"], utc=True) == _pub(gen).published_at).all()
    assert json.loads((gen / G.ARCHIVED).read_text())["recovery"] is True
    assert _clean(_verify(canon, gen))
