# publishing/generation.py
"""Immutable publication generations — what the dashboard serves and what the archive records.

A generation is the set of files ONE publication makes public, frozen when it is built:

    output/publication/<generation_id>/
        upcoming_df.parquet    the calls
        streamlit_df.parquet   past corrected reactions (no score)
        reports/<T>_report.pdf the PDF reports the digest attaches
        manifest.json          generation id, created_at (UTC), git commit, the ARTIFACT's
                               model_version, the percentile reference checksum, the
                               REPORTING WINDOW (below) and the SHA-256 + row count of
                               every file
        receipt.json           written only after the generation was activated on the
                               server AND the served pointer and file hash were read back
                               and matched: published_at (UTC, timezone-aware) and the
                               SHA-256 of manifest.json, so the manifest (and the window in
                               it) cannot change after publication without being refused
        archived.json          written by publishing/archive_calls after the canonical
                               archive recorded this generation

The reporting window is chosen ONCE, at build: `work_week_window` on the New York calendar
date of the build (utilities.time_utilities.today_ny) with the build's --weeks /
--current-week. The archive and the digest both read it from the manifest
(`resolve_window`) and never recompute it from the day they happen to run, so a Monday
publication archived or mailed on Tuesday — or from a host whose local date is already
Tuesday — still covers Monday's week. A generation without a frozen window (built before
this rule) is refused by both, never given today's window.

On the server (scripts/full_workflow.sh) a generation is uploaded into
`output/generations/<generation_id>/` — invisible — and then made live by replacing the
one-line pointer `output/CURRENT_GENERATION` with an atomic `mv`. The dashboard reads the
pointer on every page run and caches by generation (streamlit_dash/data.py), so once the
pointer moves no viewer is served the previous calls. The archive (publishing/archive_calls)
records a generation only from its receipt: nothing is archived before it is public, and
every archived call carries the generation, the artifact hash and the publication time.

    python -m publishing.generation build                       # prints the generation id last
    python -m publishing.generation receipt GEN --served-pointer P --served-sha S
    python -m publishing.generation check-live GEN              # before replacing GEN

`check-live` closes the one gap the receipt cannot: a generation that went live but whose
run died before its receipt or archive. Replacing it would leave calls customers saw out of
the record, and the next generation would be archived as the first public call. So the
workflow refuses to activate a new generation unless the live one is PROVEN recorded
(2026-12-03): its directory is here, every file matches its manifest, its receipt is valid
and bound to that manifest, archived.json names it and its artifact, and the canonical
archive holds every call it published (`live_problem`). Anything missing, unreadable or
inconsistent refuses — a generation that is not here is not "built elsewhere, fine"; a
pointer the workflow could not read is not "first deployment" (only `check-live --none`,
passed when the server confirmed it has no pointer, is). The refusal prints how to finish
the SAME generation from its original files: restore the directory from the server's copy
(the workflow uploads receipt.json and archived.json there too), write a late receipt only
if no valid one exists (`receipt --recovery`: published_at is the confirmation time, never
earlier — a recovered receipt is never mailed), then archive. Archiving a verified
generation has no age limit (publishing/archive_calls keeps the receipt's published_at), so
the block can always be cleared from the original artifacts; only the DIGEST refuses a
generation older than 24 h, because mailing it would present old calls as new.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config
from utilities.data_utilities import work_week_window
from utilities.time_utilities import today_ny

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLICATION_ROOT = REPO_ROOT / "output" / "publication"
CALLS_FILE = "upcoming_df.parquet"
HISTORY_FILE = "streamlit_df.parquet"
FILES = (CALLS_FILE, HISTORY_FILE)
REPORTS = "reports"                      # PDFs inside a generation: reports/<T>_report.pdf
MANIFEST = "manifest.json"
RECEIPT = "receipt.json"
ARCHIVED = "archived.json"
POINTER = "CURRENT_GENERATION"           # on the server, under output/
GENERATION_ID = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{10}")   # build_generation's ids
# Where scripts/full_workflow.sh puts generations; used only to print recovery commands.
SERVER = "root@harbor-markets.com"
SERVER_GENERATIONS = "/var/www/breakwater/output/generations"
# Bumped when the dashboard needs different files or columns; the dashboard refuses a
# generation whose schema it does not know instead of rendering it wrongly.
DASHBOARD_SCHEMA = 1


class GenerationError(RuntimeError):
    """A generation is incomplete, altered, or does not match what was served."""


@dataclass(frozen=True)
class Publication:
    """One publication, as the archive needs it. `verified` is True only when it came from
    a receipt that matched the served generation (load_publication), and then `window` is
    the reporting window frozen in its manifest. Unverified (scratch) publications may
    carry window=None; the archive then derives one from published_at."""
    generation_id: str
    published_at: pd.Timestamp          # timezone-aware
    artifact_sha256: str                # SHA-256 of the published calls file
    model_version: str                  # read from the artifact, not from config
    calls_path: Path
    verified: bool
    window: dict | None = None          # manifest["reporting_window"]
    # True when the receipt was written after the fact (`receipt --recovery`): published_at
    # is then the time the read-back confirmed it live, LATER than it really went public.
    # Archived as a recovery; never mailed.
    recovered_receipt: bool = False


def make_reporting_window(decided_on, weeks: int = 1, current_week: bool = False) -> dict:
    """The reporting window a publication decided on `decided_on` (a New York date),
    through the one work-week rule (work_week_window)."""
    decided_on = pd.Timestamp(decided_on).normalize()
    start, end = work_week_window(today=decided_on, weeks=weeks, current_week=current_week)
    return {"start": str(start.date()), "end": str(end.date()), "weeks": int(weeks),
            "current_week": bool(current_week), "decided_on_ny": str(decided_on.date()),
            "rule": "utilities.data_utilities.work_week_window"}


def window_bounds(window: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(window["start"]), pd.Timestamp(window["end"])


def check_reporting_window(manifest: dict) -> dict:
    """The manifest's frozen window, after checking it is present and is exactly what the
    work-week rule gives for its own decision date and options. Never inferred."""
    w = manifest.get("reporting_window")
    if not w:
        raise GenerationError(
            f"{manifest.get('generation_id')}: the manifest has no reporting window (built "
            "before windows were frozen). Its original week cannot be recovered from today's "
            "date, so it is neither archived nor mailed.")
    try:
        want = make_reporting_window(w["decided_on_ny"], w["weeks"], w["current_week"])
    except (KeyError, TypeError, ValueError) as e:
        raise GenerationError(f"{manifest.get('generation_id')}: malformed reporting window {w}") from e
    if {k: w.get(k) for k in want} != want:
        raise GenerationError(f"{manifest.get('generation_id')}: reporting window {w} is not "
                              f"what the work-week rule gives ({want})")
    return w


def resolve_window(publication: "Publication", weeks: int | None = None,
                   current_week: bool | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(start, end) a consumer (archive, digest) must use for `publication`.

    A frozen window is returned as is. Options given again on a retry (--weeks,
    --current-week) are re-read against the publication's OWN decision date, and refused
    if they would select a different window — a retry never silently changes the week.
    Without a frozen window (unverified scratch publications only) the window is derived
    from the New York date of published_at."""
    if publication.window is None:
        if publication.verified:
            raise GenerationError(f"{publication.generation_id}: verified publication without a window")
        w = make_reporting_window(today_ny(pd.Timestamp(publication.published_at).to_pydatetime()),
                                  weeks or 1, bool(current_week))
        return window_bounds(w)
    w = publication.window
    if weeks is not None or current_week is not None:
        asked = make_reporting_window(
            w["decided_on_ny"], w["weeks"] if weeks is None else weeks,
            w["current_week"] if current_week is None else current_week)
        if (asked["start"], asked["end"]) != (w["start"], w["end"]):
            raise GenerationError(
                f"generation {publication.generation_id} was published for "
                f"{w['start']}..{w['end']} (decided {w['decided_on_ny']}, weeks={w['weeks']}, "
                f"current_week={w['current_week']}); the options given now would select "
                f"{asked['start']}..{asked['end']}. A frozen window is never changed on a retry.")
    return window_bounds(w)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def artifact_model_version(calls: pd.DataFrame) -> str:
    """The single model version the calls file says produced it."""
    versions = sorted(calls["model_version"].dropna().astype(str).unique()) \
        if "model_version" in calls.columns else []
    if len(versions) != 1:
        raise GenerationError(f"calls file must carry exactly one model_version, found {versions}")
    return versions[0]


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def build_generation(src_dir=REPO_ROOT / "output", root=PUBLICATION_ROOT, now=None,
                     reports_dir=None, weeks: int = 1, current_week: bool = False) -> dict:
    """Freeze the current output files — and the run's PDF reports, which the digest
    attaches — into a new generation; return its manifest. The reporting window is decided
    here, once, from the New York date of `now` (see the module docstring)."""
    src_dir, root = Path(src_dir), Path(root)
    if reports_dir is None:
        from utilities.output_utilities import latest_run_output_dir
        reports_dir = Path(latest_run_output_dir()) / "reports"
    reports_dir = Path(reports_dir)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise GenerationError("build time must be timezone-aware")
    window = make_reporting_window(today_ny(now), weeks, current_week)
    for name in FILES:
        if not (src_dir / name).exists():
            raise GenerationError(f"{src_dir / name} not found — run the pipeline first")
    calls = pd.read_parquet(src_dir / CALLS_FILE)
    version = artifact_model_version(calls)
    if version != config.MODEL_VERSION:
        raise GenerationError(f"calls file was produced by model {version}, this code is "
                              f"{config.MODEL_VERSION} — rerun the pipeline")
    shas = {name: sha256_file(src_dir / name) for name in FILES}
    gen_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}-{shas[CALLS_FILE][:10]}"
    gen_dir = root / gen_id
    gen_dir.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in FILES:
        shutil.copyfile(src_dir / name, gen_dir / name)
        if sha256_file(gen_dir / name) != shas[name]:
            raise GenerationError(f"{name} changed while it was being copied")
        files[name] = {"sha256": shas[name], "rows": int(len(pd.read_parquet(gen_dir / name)))}
    pdfs = sorted(reports_dir.glob("*_report.pdf")) if reports_dir.is_dir() else []
    if pdfs:
        (gen_dir / REPORTS).mkdir()
    for pdf in pdfs:
        rel = f"{REPORTS}/{pdf.name}"
        shutil.copyfile(pdf, gen_dir / rel)
        files[rel] = {"sha256": sha256_file(gen_dir / rel)}
    reference = json.loads((REPO_ROOT / "scoring" / "model_b_reference.json").read_text())
    manifest = {
        "generation_id": gen_id,
        "created_at": now.isoformat(),
        "git_commit": _git_commit(),
        "model_version": version,
        "reference_sha256": reference["sha256"],
        "dashboard_schema": DASHBOARD_SCHEMA,
        "reporting_window": window,
        "files": files,
    }
    (gen_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def verify_generation(gen_dir) -> dict:
    """The manifest, after checking every file against it."""
    gen_dir = Path(gen_dir)
    if not (gen_dir / MANIFEST).exists():
        raise GenerationError(f"{gen_dir} has no {MANIFEST}")
    manifest = json.loads((gen_dir / MANIFEST).read_text())
    if manifest.get("generation_id") != gen_dir.name:
        raise GenerationError(f"{gen_dir} holds the manifest of {manifest.get('generation_id')}")
    for name, meta in manifest["files"].items():
        if not (gen_dir / name).exists() or sha256_file(gen_dir / name) != meta["sha256"]:
            raise GenerationError(f"{gen_dir / name} does not match its manifest")
    return manifest


def write_receipt(gen_dir, served_pointer: str, served_sha256: str, now=None,
                  recovery: bool = False, served_manifest_sha256: str | None = None) -> dict:
    """Record that this generation is live — only if the server's pointer names it and the
    file it serves is byte-identical to the manifest. A retry for the same generation
    returns the existing receipt unchanged (the first publication time stands); an existing
    receipt that does not verify is refused, never silently kept or replaced.

    `recovery=True` is for a generation found live WITHOUT a valid receipt (check-live):
    the server's manifest hash must match too (the local copy is the one the server holds),
    a valid existing receipt is still returned unchanged, an invalid one is moved aside to
    receipt.rejected-<time>.json (kept as evidence), and the new receipt says `recovered`:
    its published_at is NOW, when the read-back confirmed it live — never earlier, because
    the time it really went live was not recorded."""
    gen_dir = Path(gen_dir)
    manifest = verify_generation(gen_dir)
    gen_id = manifest["generation_id"]
    if served_pointer.strip() != gen_id:
        raise GenerationError(f"server serves generation {served_pointer.strip()!r}, not {gen_id}")
    if served_sha256.strip() != manifest["files"][CALLS_FILE]["sha256"]:
        raise GenerationError("the served calls file differs from the generation's")
    if recovery and (served_manifest_sha256 or "").strip() != sha256_file(gen_dir / MANIFEST):
        raise GenerationError("the local manifest is not the one the server holds — restore "
                              "the generation from the server's copy first")
    now = now or datetime.now(timezone.utc)
    if (gen_dir / RECEIPT).exists():
        try:
            return check_receipt(gen_dir, manifest)
        except GenerationError as e:
            if not recovery:
                raise GenerationError(f"{e} — refusing to keep or overwrite it (see "
                                      "`check-live` for the recovery steps)") from e
            (gen_dir / RECEIPT).rename(
                gen_dir / f"receipt.rejected-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json")
    receipt = {"generation_id": gen_id,
               "published_at": now.isoformat(),
               "served_pointer": served_pointer.strip(),
               "served_calls_sha256": served_sha256.strip(),
               "manifest_sha256": sha256_file(gen_dir / MANIFEST)}
    if recovery:
        receipt["recovered"] = True
        receipt["note"] = ("written after the fact: published_at is when the read-back "
                           "confirmed this generation live; it went live earlier, at a "
                           "time no receipt recorded")
    (gen_dir / RECEIPT).write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def check_receipt(gen_dir, manifest: dict) -> dict:
    """The generation's receipt, after checking it is readable, names this generation and
    its served calls file, is bound to this exact manifest, and has a timezone-aware
    published_at. Raises GenerationError otherwise."""
    gen_dir = Path(gen_dir)
    if not (gen_dir / RECEIPT).exists():
        raise GenerationError(f"{gen_dir.name} has no receipt — it was never verified as served")
    try:
        receipt = json.loads((gen_dir / RECEIPT).read_text())
    except (OSError, ValueError) as e:
        raise GenerationError(f"{gen_dir.name}: receipt is unreadable") from e
    if not isinstance(receipt, dict):
        raise GenerationError(f"{gen_dir.name}: receipt is malformed")
    if (receipt.get("generation_id") != manifest["generation_id"]
            or receipt.get("served_calls_sha256") != manifest["files"][CALLS_FILE]["sha256"]):
        raise GenerationError(f"{gen_dir.name}: receipt does not match the manifest")
    if receipt.get("manifest_sha256") != sha256_file(gen_dir / MANIFEST):
        raise GenerationError(f"{gen_dir.name}: the manifest is not the one the receipt "
                              "confirmed (changed after publication, or a receipt from "
                              "before manifests were bound)")
    try:
        published_at = pd.Timestamp(receipt["published_at"])
    except (KeyError, TypeError, ValueError) as e:
        raise GenerationError(f"{gen_dir.name}: receipt has no valid published_at") from e
    if published_at.tzinfo is None:
        raise GenerationError(f"{gen_dir.name}: published_at carries no timezone")
    return receipt


def load_publication(gen_dir) -> Publication:
    """A verified Publication from a generation's manifest and receipt."""
    gen_dir = Path(gen_dir)
    manifest = verify_generation(gen_dir)
    receipt = check_receipt(gen_dir, manifest)
    window = check_reporting_window(manifest)
    published_at = pd.Timestamp(receipt["published_at"])
    calls = pd.read_parquet(gen_dir / CALLS_FILE)
    if artifact_model_version(calls) != manifest["model_version"]:
        raise GenerationError(f"{gen_dir.name}: calls file and manifest disagree on the model")
    return Publication(generation_id=manifest["generation_id"], published_at=published_at,
                       artifact_sha256=manifest["files"][CALLS_FILE]["sha256"],
                       model_version=manifest["model_version"],
                       calls_path=gen_dir / CALLS_FILE, verified=True, window=window,
                       recovered_receipt=bool(receipt.get("recovered", False)))


def mark_archived(gen_dir, counts: dict, now=None) -> None:
    """Record that the canonical archive holds this generation (publishing/archive_calls).
    `counts` carries the artifact hash and any recovery details (archive_calls.main)."""
    (Path(gen_dir) / ARCHIVED).write_text(json.dumps(
        {**counts, "generation_id": Path(gen_dir).name,
         "archived_at": (now or datetime.now(timezone.utc)).isoformat()},
        indent=1, default=str) + "\n")


def live_problem(gen_dir, db_path=None) -> str | None:
    """Why the live generation `gen_dir` is NOT proven recorded; None when it is.

    Proven recorded = the directory exists here, every file matches its manifest, the
    receipt is valid and bound to that manifest, archived.json names this generation and
    its artifact, and the prediction archive at `db_path` (default: config's, i.e. the
    canonical one) holds every call this generation published CORRECTLY
    (archive_calls.verify_archive: its own intact row, or an identical verified call
    published before it). Anything else is a reason
    to refuse replacing it."""
    from publishing.archive_calls import verify_archive      # imports this module
    gen_dir = Path(gen_dir)
    if not gen_dir.is_dir():
        return (f"its directory {gen_dir} is not on this machine, so nothing proves its "
                "calls were receipted and archived")
    try:
        pub = load_publication(gen_dir)
    except GenerationError as e:
        return f"it cannot be verified: {e}"
    if not (gen_dir / ARCHIVED).exists():
        return "it has a valid receipt but no archived.json (never archived)"
    try:
        rec = json.loads((gen_dir / ARCHIVED).read_text())
    except (OSError, ValueError):
        return "its archived.json is unreadable"
    if (not isinstance(rec, dict) or rec.get("generation_id") != pub.generation_id
            or rec.get("artifact_sha256") != pub.artifact_sha256):
        return "its archived.json does not name this generation and artifact"
    v = verify_archive(pub, db_path or config.PREDICTIONS_DB_PATH)
    if v["mismatched"]:
        first = "; ".join(f"{s}: {', '.join(r)}" for s, r in v["mismatched"][:3])
        return (f"the prediction archive holds {len(v['mismatched'])} row(s) for it that do "
                f"not match its published calls ({first}) — evidence kept; investigate the "
                "archive before recording or replacing anything (the archive step refuses "
                "these rows rather than overwrite them)")
    missing = v["missing"]
    if missing:
        return (f"the prediction archive lacks {len(missing)} of its published call(s) "
                f"({', '.join(missing[:8])}{' …' if len(missing) > 8 else ''})")
    return None


def _recovery_steps(gen: str) -> str:
    src = f"{SERVER}:{SERVER_GENERATIONS}/{gen}/"
    lines = [
        "Its calls were public. Finish recording THIS generation from its original files —",
        "nothing is rebuilt or rescored:",
        "  1. If it is missing or damaged here, restore it from the server's copy (every file",
        "     is checked against the manifest; the server copy carries the original receipt",
        "     and published_at when the run got that far):",
        f"       rsync -avz {src} output/publication/{gen}/",
        "  2. Only if it still has no valid receipt: confirm it is the one served and write a",
        "     LATE receipt (published_at = now, never earlier; it is archived as a recovery",
        "     and never mailed; an invalid receipt is kept as receipt.rejected-*.json):",
        f"       ssh {SERVER} \"cat {SERVER_GENERATIONS}/../{POINTER}; sha256sum "
        f"{SERVER_GENERATIONS}/{gen}/{CALLS_FILE} {SERVER_GENERATIONS}/{gen}/{MANIFEST}\"",
        f"       python -m publishing.generation receipt {gen} --recovery --served-pointer {gen} "
        "--served-sha <calls sha> --served-manifest-sha <manifest sha>",
        f"  3. python -m publishing.archive_calls --published --generation {gen}"
        "   # any age, idempotent, keeps published_at",
        f"  4. python -m publishing.generation check-live {gen}   # must report it recorded",
        f"  5. rsync -avz output/publication/{gen}/{RECEIPT} output/publication/{gen}/{ARCHIVED} {src}",
        "  then rerun scripts/full_workflow.sh. Its digest only within 24 h of a receipt written",
        f"  at publication: python -m cron.cron_weekly_digest --generation {gen}",
        "If neither this machine nor the server holds a copy that verifies, STOP: the calls",
        "cannot be recorded from their original artifacts, and rebuilding them would record",
        "different calls. Replacing it is then a manual decision, outside this tool.",
    ]
    return "\n".join(lines) + "\n"


def check_live(generation: str | None, none_live: bool = False, root=None, db_path=None) -> int:
    """Exit status for `check-live`: 0 only when there is no live generation (the server
    confirmed it: none_live) or the live one is proven recorded (`live_problem`); 5
    otherwise, with the recovery steps."""
    root = Path(root or PUBLICATION_ROOT)
    gen = (generation or "").strip()
    if none_live:
        if gen:
            print("REFUSING: --none and a live generation id together.", file=sys.stderr)
            return 5
        print("The server has no live generation pointer: first generation.")
        return 0
    if not gen:
        print("\nREFUSING TO REPLACE THE LIVE GENERATION: the server's pointer was not read or "
              "is empty, so nothing shows whether a live generation is recorded. Check "
              f"{SERVER_GENERATIONS}/../{POINTER} on the server. (A first deployment, with no "
              "pointer, is `check-live --none`.)\n", file=sys.stderr)
        return 5
    if not GENERATION_ID.fullmatch(gen):
        print(f"\nREFUSING TO REPLACE THE LIVE GENERATION: the server's pointer holds {gen!r}, "
              "which is not a generation id. Investigate the server before publishing.\n",
              file=sys.stderr)
        return 5
    why = live_problem(root / gen, db_path)
    if why:
        print(f"\nREFUSING TO REPLACE live generation {gen}: {why}.\n{_recovery_steps(gen)}",
              file=sys.stderr)
        return 5
    print(f"Live generation {gen} is receipted and archived (every published call is in the archive).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build or confirm a publication generation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="freeze output/ into a new generation; prints its id last")
    b.add_argument("--weeks", type=int, default=1, choices=(1, 2),
                   help="whole Mon-Fri work weeks the publication covers (frozen in the manifest)")
    b.add_argument("--current-week", action="store_true",
                   help="cover THIS week's Mon-Fri whatever day it is (frozen in the manifest)")
    r = sub.add_parser("receipt", help="record that GEN is live, after reading the server back")
    r.add_argument("generation")
    r.add_argument("--served-pointer", required=True)
    r.add_argument("--served-sha", required=True)
    r.add_argument("--recovery", action="store_true",
                   help="late receipt for a live generation that has none (see check-live)")
    r.add_argument("--served-manifest-sha", default=None,
                   help="with --recovery: SHA-256 of the server's copy of manifest.json")
    c = sub.add_parser("check-live", help="exit 5 unless the live generation GEN is proven "
                                          "recorded (or --none: the server has no pointer)")
    c.add_argument("generation", nargs="?", default="")
    c.add_argument("--none", action="store_true", dest="none_live",
                   help="the server confirmed it has no CURRENT_GENERATION (first deployment)")
    a = ap.parse_args(argv)
    if a.cmd == "check-live":
        return check_live(a.generation, none_live=a.none_live)
    try:
        if a.cmd == "build":
            m = build_generation(weeks=a.weeks, current_week=a.current_week)
            w = m["reporting_window"]
            print(f"Built generation {m['generation_id']} ({m['files'][CALLS_FILE]['rows']} calls, "
                  f"model {m['model_version']}, reporting window {w['start']}..{w['end']})")
            print(m["generation_id"])
        else:
            if not (PUBLICATION_ROOT / a.generation).is_dir():
                raise GenerationError(f"no generation {a.generation} under {PUBLICATION_ROOT}")
            rec = write_receipt(PUBLICATION_ROOT / a.generation, a.served_pointer, a.served_sha,
                                recovery=a.recovery, served_manifest_sha256=a.served_manifest_sha)
            print(f"Generation {rec['generation_id']} confirmed live at {rec['published_at']}"
                  + (" (LATE receipt: recovery)" if rec.get("recovered") else ""))
    except GenerationError as e:
        print(f"\nPUBLICATION FAILED: {e}\n", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
