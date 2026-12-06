"""A live generation is never replaced unless it is PROVEN recorded (2026-12-03).

`publishing.generation check-live` used to return success when the live generation's
directory was not on this machine ("built elsewhere") and when the server's pointer came
back empty — which is also what a failed `ssh` produced. Either way the workflow then
replaced a generation whose calls customers had seen, and those calls never reached the
prospective record. It also accepted a receipt or archived.json by their mere existence.

Now check-live passes only for `--none` (the server confirmed it has no pointer: first
deployment) or a live generation whose directory is here, whose files match its manifest,
whose receipt is valid and bound to that manifest, whose archived.json names it and its
artifact, and whose every published call is in the prediction archive. Recovery restores
the ORIGINAL generation (the server's copy, which since this change also carries the
receipt and archived.json), keeps the original published_at where a receipt exists, and
otherwise writes a LATE receipt (published_at = confirmation time, never earlier; archived
as a recovery; never mailed).

Fixed calendar: generation built Monday 2026-11-30 14:00 New York, made live at 14:05.

Run with:  pytest testing/test_live_generation.py -v
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import publishing.archive_calls as AC
import publishing.generation as G
from testing.test_publication_recovery import (MONDAY_2PM_NY, _archive, _rows,  # noqa: F401
                                               canonical_untouched, env, mailer)

LIVE_AT = MONDAY_2PM_NY + pd.Timedelta(minutes=5)


@pytest.fixture
def server(tmp_path):
    """The droplet's output/generations/, as the workflow fills it: the generation's files
    on upload, then copies of receipt.json and archived.json after those steps."""
    root = tmp_path / "server_generations"
    root.mkdir()

    def upload(gen_dir, *names):
        dest = root / gen_dir.name
        if not dest.exists():          # step 5: the generation as built
            shutil.copytree(gen_dir, dest, ignore=shutil.ignore_patterns(G.RECEIPT, G.ARCHIVED))
        for n in names:                # steps 6/7: the evidence copies
            shutil.copy2(gen_dir / n, dest / n)
        return dest

    def restore(gen_name, local_root):
        """`rsync -avz <server>/<gen>/ output/publication/<gen>/` (no --delete)."""
        shutil.copytree(root / gen_name, local_root / gen_name, dirs_exist_ok=True)
        return local_root / gen_name

    return upload, restore


def _check(gen, capsys=None, **kw):
    code = G.check_live(gen, **kw)
    err = capsys.readouterr().err if capsys else ""
    return code, err


def _served(gen_dir):
    m = G.verify_generation(gen_dir)
    return m["files"][G.CALLS_FILE]["sha256"], G.sha256_file(gen_dir / G.MANIFEST)


def _recovery_receipt(gen_dir, at):
    calls_sha, manifest_sha = _served(gen_dir)
    return G.write_receipt(gen_dir, gen_dir.name, calls_sha, now=at.to_pydatetime(),
                           recovery=True, served_manifest_sha256=manifest_sha)


# ── the states check-live must tell apart ──────────────────────────────────────

def test_first_deployment_with_no_live_generation_passes(capsys):
    assert _check(None, capsys, none_live=True)[0] == 0
    assert G.main(["check-live", "--none"]) == 0


def test_none_with_a_generation_id_is_contradictory(capsys):
    assert _check("20261130T190000Z-0123456789", capsys, none_live=True)[0] == 5


def test_a_correctly_archived_live_generation_passes(env, monkeypatch, capsys):
    canon, root, build = env
    gen = build(receipt_at=LIVE_AT)
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(minutes=1)) == 0
    code, _ = _check(gen.name, capsys, root=root)
    assert code == 0


@pytest.mark.parametrize("pointer", ["", "   ", "\n"])
def test_an_unread_or_empty_pointer_is_not_a_first_deployment(capsys, pointer):
    """The old workflow ran `cat … || true`: a failed ssh gave "", which passed."""
    code, err = _check(pointer, capsys)
    assert code == 5 and "pointer was not read or is empty" in err


@pytest.mark.parametrize("pointer", ["gen-previous", "../../etc", "20261130T190000Z-XYZ"])
def test_a_pointer_that_is_not_a_generation_id_refuses(capsys, pointer):
    code, err = _check(pointer, capsys)
    assert code == 5 and "not a generation id" in err


def test_a_live_generation_missing_its_local_directory_refuses(env, monkeypatch, capsys):
    canon, root, build = env
    gen = build(receipt_at=LIVE_AT)
    assert _archive(monkeypatch, gen, LIVE_AT) == 0
    shutil.rmtree(gen)
    code, err = _check(gen.name, capsys, root=root)
    assert code == 5
    assert "not on this machine" in err
    assert f"rsync -avz {G.SERVER}:{G.SERVER_GENERATIONS}/{gen.name}/ output/publication/{gen.name}/" in err


def _bad_json(gen):         (gen / G.RECEIPT).write_text("{not json")
def _not_a_dict(gen):       (gen / G.RECEIPT).write_text("[1, 2]")
def _other_manifest(gen):
    r = json.loads((gen / G.RECEIPT).read_text()); r["manifest_sha256"] = "0" * 64
    (gen / G.RECEIPT).write_text(json.dumps(r))
def _no_timezone(gen):
    r = json.loads((gen / G.RECEIPT).read_text()); r["published_at"] = "2026-11-30T19:05:00"
    (gen / G.RECEIPT).write_text(json.dumps(r))
def _no_receipt(gen):       (gen / G.RECEIPT).unlink()
def _calls_changed(gen):
    df = pd.read_parquet(gen / G.CALLS_FILE); df.loc[0, "risk_score"] = 1.0
    df.to_parquet(gen / G.CALLS_FILE)


@pytest.mark.parametrize("damage", [_no_receipt, _bad_json, _not_a_dict, _other_manifest,
                                    _no_timezone, _calls_changed])
def test_a_missing_or_corrupted_receipt_or_artifact_refuses(env, monkeypatch, capsys, damage):
    """Even a generation that WAS archived: what is here no longer proves it."""
    canon, root, build = env
    gen = build(receipt_at=LIVE_AT)
    assert _archive(monkeypatch, gen, LIVE_AT) == 0
    damage(gen)
    code, err = _check(gen.name, capsys, root=root)
    assert code == 5 and "cannot be verified" in err


def _no_archived(gen):      (gen / G.ARCHIVED).unlink()
def _archived_bad_json(gen): (gen / G.ARCHIVED).write_text("nope")
def _archived_other_gen(gen):
    r = json.loads((gen / G.ARCHIVED).read_text()); r["generation_id"] = "20990101T000000Z-0123456789"
    (gen / G.ARCHIVED).write_text(json.dumps(r))
def _archived_other_artifact(gen):
    r = json.loads((gen / G.ARCHIVED).read_text()); r["artifact_sha256"] = "f" * 64
    (gen / G.ARCHIVED).write_text(json.dumps(r))
def _archived_old_format(gen):   # archived.json as the 2026-12-03 code wrote it
    r = json.loads((gen / G.ARCHIVED).read_text())
    r.pop("generation_id"); r.pop("artifact_sha256")
    (gen / G.ARCHIVED).write_text(json.dumps(r))


@pytest.mark.parametrize("damage", [_no_archived, _archived_bad_json, _archived_other_gen,
                                    _archived_other_artifact, _archived_old_format])
def test_a_missing_or_invalid_archival_confirmation_refuses(env, monkeypatch, capsys, damage):
    canon, root, build = env
    gen = build(receipt_at=LIVE_AT)
    assert _archive(monkeypatch, gen, LIVE_AT) == 0
    damage(gen)
    code, err = _check(gen.name, capsys, root=root)
    assert code == 5 and "archived.json" in err


def test_archived_json_without_the_calls_in_the_archive_refuses(env, monkeypatch, capsys):
    """archived.json is a note, not the record: the archive itself must hold the calls
    (e.g. db/predictions.duckdb was reset to an older commit after the run)."""
    canon, root, build = env
    gen = build(receipt_at=LIVE_AT)
    assert _archive(monkeypatch, gen, LIVE_AT) == 0
    canon.unlink()
    code, err = _check(gen.name, capsys, root=root)
    assert code == 5 and "lacks 4 of its published call(s) (AAA, BBB, CCC, UUU)" in err
    # the same archive step (idempotent) completes it
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(days=2)) == 0
    assert _check(gen.name, capsys, root=root)[0] == 0


def test_a_call_already_published_identically_counts_as_recorded(env, monkeypatch, capsys):
    """The writer deliberately adds no row for a call identical to one already archived
    (the first publication stands); check-live must not ask for it again."""
    canon, root, build = env
    first = build(receipt_at=LIVE_AT)
    assert _archive(monkeypatch, first, LIVE_AT) == 0
    second = build(built_at=MONDAY_2PM_NY + pd.Timedelta(hours=1),
                   receipt_at=LIVE_AT + pd.Timedelta(hours=1))
    assert _archive(monkeypatch, second, LIVE_AT + pd.Timedelta(hours=1)) == 0
    assert set(_rows(canon)["generation_id"]) == {first.name}      # nothing new to record
    assert _check(second.name, capsys, root=root)[0] == 0


def test_rebuilding_new_predictions_does_not_clear_the_block(env, monkeypatch, capsys):
    """Only the live generation's own files can prove it recorded: building (and even
    archiving) a new generation leaves the unrecorded live one blocking."""
    canon, root, build = env
    live = build(receipt_at=False)                                  # died before receipt
    newer = build(built_at=MONDAY_2PM_NY + pd.Timedelta(days=7),
                  receipt_at=MONDAY_2PM_NY + pd.Timedelta(days=7, minutes=5))
    assert _archive(monkeypatch, newer, MONDAY_2PM_NY + pd.Timedelta(days=7)) == 0
    assert _check(live.name, capsys, root=root)[0] == 5


# ── recovery from the original generation ─────────────────────────────────────

def test_recovery_restores_the_original_receipt_and_published_at(env, server, monkeypatch, capsys):
    """Local copy lost after the receipt (the run died at the archive step): the server's
    copy restores the original receipt, and the archive records the ORIGINAL time."""
    canon, root, build = env
    upload, restore = server
    gen = build(receipt_at=LIVE_AT)
    upload(gen, G.RECEIPT)
    original = json.loads((gen / G.RECEIPT).read_text())
    shutil.rmtree(gen)
    assert _check(gen.name, capsys, root=root)[0] == 5
    restore(gen.name, root)
    assert json.loads((gen / G.RECEIPT).read_text()) == original
    assert _check(gen.name, capsys, root=root)[0] == 5             # receipted, not archived
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(hours=2)) == 0
    rows = _rows(canon)
    assert (pd.to_datetime(rows["published_at"], utc=True) == LIVE_AT).all()
    assert set(rows["generation_id"]) == {gen.name}
    assert _check(gen.name, capsys, root=root)[0] == 0


def test_recovery_more_than_24_hours_after_publication(env, server, monkeypatch, capsys):
    canon, root, build = env
    upload, restore = server
    gen = build(receipt_at=LIVE_AT)
    upload(gen, G.RECEIPT)
    shutil.rmtree(gen)
    restore(gen.name, root)
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(days=9)) == 0
    assert "RECOVERY" in capsys.readouterr().out
    rows = _rows(canon)
    assert (pd.to_datetime(rows["published_at"], utc=True) == LIVE_AT).all()
    assert json.loads((gen / G.ARCHIVED).read_text())["recovery"] is True
    assert _check(gen.name, capsys, root=root)[0] == 0


def test_a_late_receipt_is_never_backdated_and_never_mailed(env, server, monkeypatch, capsys, mailer):
    """No receipt anywhere (the run died between activation and read-back): the late
    receipt says when the generation was CONFIRMED live, later than it went public."""
    canon, root, build = env
    upload, restore = server
    dg, sent, send = mailer
    gen = build(receipt_at=False)
    upload(gen)
    shutil.rmtree(gen)
    restore(gen.name, root)
    confirmed = LIVE_AT + pd.Timedelta(days=3)
    rec = _recovery_receipt(gen, confirmed)
    assert rec["recovered"] is True and pd.Timestamp(rec["published_at"]) == confirmed
    assert _archive(monkeypatch, gen, confirmed + pd.Timedelta(minutes=1)) == 0
    archived = json.loads((gen / G.ARCHIVED).read_text())
    assert archived["recovery"] is True and archived["recovered_receipt"] is True
    rows = _rows(canon)
    assert (pd.to_datetime(rows["published_at"], utc=True) == confirmed).all()
    assert _check(gen.name, capsys, root=root)[0] == 0
    with pytest.raises(Exception, match="late .*receipt"):
        send(gen, confirmed + pd.Timedelta(minutes=2))               # fresh receipt, still refused
    assert sent == []


def test_a_late_receipt_needs_the_server_s_own_manifest(env, server):
    canon, root, build = env
    gen = build(receipt_at=False)
    calls_sha, _ = _served(gen)
    with pytest.raises(G.GenerationError, match="not the one the server holds"):
        G.write_receipt(gen, gen.name, calls_sha, recovery=True,
                        served_manifest_sha256="0" * 64)
    assert not (gen / G.RECEIPT).exists()


def test_a_valid_receipt_is_never_replaced_by_a_late_one(env):
    canon, root, build = env
    gen = build(receipt_at=LIVE_AT)
    original = json.loads((gen / G.RECEIPT).read_text())
    assert _recovery_receipt(gen, LIVE_AT + pd.Timedelta(days=5)) == original
    assert json.loads((gen / G.RECEIPT).read_text()) == original


def test_a_corrupted_receipt_is_kept_as_evidence_and_replaced_only_by_recovery(env, capsys):
    canon, root, build = env
    gen = build(receipt_at=LIVE_AT)
    (gen / G.RECEIPT).write_text("{garbled")
    calls_sha, _ = _served(gen)
    with pytest.raises(G.GenerationError, match="refusing to keep or overwrite"):
        G.write_receipt(gen, gen.name, calls_sha)                    # the normal path
    at = LIVE_AT + pd.Timedelta(days=1)
    rec = _recovery_receipt(gen, at)
    assert rec["recovered"] is True and pd.Timestamp(rec["published_at"]) == at
    kept = list(gen.glob("receipt.rejected-*.json"))
    assert len(kept) == 1 and kept[0].read_text() == "{garbled"


def test_restored_files_must_match_the_original_manifest(env, server, monkeypatch, capsys):
    """Recovery uses the original artifacts: a restored copy whose calls differ from the
    manifest is refused by check-live and by the archive."""
    canon, root, build = env
    upload, restore = server
    gen = build(receipt_at=LIVE_AT)
    up = upload(gen, G.RECEIPT)
    _calls_changed(up)                                              # server copy tampered
    shutil.rmtree(gen)
    restore(gen.name, root)
    assert _check(gen.name, capsys, root=root)[0] == 5
    assert _archive(monkeypatch, gen, LIVE_AT + pd.Timedelta(hours=1)) == 3
    assert _rows(canon).empty


def test_replacement_succeeds_after_recovery(env, server, monkeypatch, capsys):
    """Blocked → recovered from the server copy → archived → check-live passes → the next
    generation goes through the normal path; both publications stay in the archive."""
    canon, root, build = env
    upload, restore = server
    live = build(receipt_at=LIVE_AT)
    upload(live, G.RECEIPT)
    shutil.rmtree(live)
    assert _check(live.name, capsys, root=root)[0] == 5
    restore(live.name, root)
    assert _archive(monkeypatch, live, LIVE_AT + pd.Timedelta(days=2)) == 0
    assert _check(live.name, capsys, root=root)[0] == 0
    # the replacement: a new generation a week later, published and archived normally
    nxt_at = MONDAY_2PM_NY + pd.Timedelta(days=7)
    nxt = build(built_at=nxt_at, receipt_at=nxt_at + pd.Timedelta(minutes=5))
    assert _archive(monkeypatch, nxt, nxt_at + pd.Timedelta(minutes=6)) == 0
    assert _check(nxt.name, capsys, root=root)[0] == 0
    rows = _rows(canon)
    first = rows[rows["generation_id"] == live.name]
    assert sorted(first["stock"]) == ["AAA", "BBB", "CCC", "UUU"]
    assert (pd.to_datetime(first["published_at"], utc=True) == LIVE_AT).all()
    assert "NXT" in set(rows[rows["generation_id"] == nxt.name]["stock"])


def test_the_refusal_prints_the_full_recovery_procedure(env, capsys):
    canon, root, build = env
    gen = build(receipt_at=False)
    code, err = _check(gen.name, capsys, root=root)
    assert code == 5
    for step in (f"rsync -avz {G.SERVER}:{G.SERVER_GENERATIONS}/{gen.name}/",
                 f"receipt {gen.name} --recovery --served-pointer {gen.name}",
                 "--served-manifest-sha",
                 f"archive_calls --published --generation {gen.name}",
                 f"check-live {gen.name}",
                 "never earlier"):
        assert step in err, step
