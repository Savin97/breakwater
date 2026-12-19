# Session Memory

Read at the start of every session. Newest entry first. At the end of a session, add a
dated entry at the top of the log and rewrite **Current state**. The full text of older
entries is in git history (condensed 2026-09-29 from 1,304 lines + 7 side files).

## How to write for this user — read before replying

**No consultant jargon. Say the plain thing.** Corrected 2026-09-28: "scope it" and
"park it" were both used and neither landed. Write "plan out what it involves before
starting" and "leave it for now". Same for deliverable, workstream, bandwidth, circle
back, align on, surface it: if a word describes a *process* rather than a *thing being
done*, replace it with the thing being done.

- **Never create or change files outside this repo** (corrected 2026-10-13, after backups
  were written to `~/breakwater_backups/` unasked). Backups and scratch files go in a
  gitignored place inside the repo (`output/`, `db/`), or ask first.
- **Do not invent categories.** "Phase 3 deliverable" was made up; the real list is
  P3.1-P3.5 in `audit/PHASE0_AUDIT_REV2.md`. Check the source before naming something.
- **Lead with the concrete artifact, not the statistics.** A table of real events
  (tickers, scores, outcomes) explained the score-ceiling problem instantly after
  several paragraphs of AUCs and confidence intervals had not.

## Current state — updated 2026-12-19

- **2026-12-19, corrected integration, NOT COMMITTED.** What happened: the Dec 11 merge was
  committed locally on Dec 13 as `d5a22a2` but never pushed; right after, the 0.3.1
  `full_workflow.sh` ran on master (12 published 0.3.1 calls of 2026-12-13 written to master's
  archive; local `db/breakwater.duckdb` replaced by the droplet copy, `26a4f7d8…`); on Dec 19
  that archive was committed on master with the merge's message reused (`1d01261`) and pushed.
  So origin had master `1d01261`, methodology-rebuild `e3d8ed6`. Now: `origin/master` merged
  INTO local methodology-rebuild (`d5a22a2`) with `--no-commit`; only conflict
  `db/predictions.duckdb`, resolved with the re-reconciled archive: **616 rows** = 604 + the
  12 Dec 13 calls (match the run's CSV), all void, track record 0, 67 archive copies fully
  present, content sha `e5cb1049…`, file `c6ab116a…`. No code change vs `d5a22a2`; text diff vs
  reviewed `e3d8ed6` identical to Dec 11. Suite: see the report (run per file because the
  machine was out of memory with one process). Reference matches; snapshot 0 mismatches.
  Write-up: `output/release_preparation_2026_12_19/REPORT.md` (§7 commit + push, §8 changes
  to the Dec 11 checklist: expect 616 legacy rows; droplet predictions.duckdb = blob of its
  HEAD). **Do not run the 0.3.1 workflow on master again before the release** (it re-creates
  the archive conflict). Next (Michael): commit, push methodology-rebuild, then the checklist.

- **2026-12-11, master (8391e42) merged INTO methodology-rebuild** (committed locally 2026-12-13 as `d5a22a2`, not pushed; was: merge in
  progress on e3d8ed6, all resolutions staged; nothing pushed, merged into master, deployed,
  mailed; droplet not touched; price DB, reference, snapshot, output/ parquets unchanged).
  Write-up + evidence: `output/release_preparation_2026_12_11/REPORT.md` (§8 commit message,
  §10 ordered release checklist). Prediction archive reconciled to **604 rows** = 63 rebuild
  + 541 master-only 0.3.1 calls (Oct 20 – Nov 29); every row of all 49 archive copies (12 git
  blobs + local backups) present value for value; all void, no publication fields, track
  record 0; 29 unpublished 0.4.0 rows in `output/model_b_validation/scratch_*` excluded.
  Reconciliation is repeatable (`reconcile_archive.py`, content sha `79750a08…`). Original
  canonical kept read-only: `archive_backups/predictions_local_worktree.duckdb` (`0dfae6cd…`).
  Code: stage 5 and .gitignore kept from the rebuild (already had master's fixes); main.py
  newline + todo.txt from master; master's Nov 8–29 notes merged below. Suite 814 pass +
  the 2 known DOC failures; reference `--check` matches; snapshot validate 0 mismatches.
  **Checklist order changed:** the repair needs the merged code on the droplet, so merge to
  master + deploy code (crons stopped, flat legacy parquets moved aside) comes BEFORE the
  repair and swap. Still to check on the droplet (no access here): `git status` and sha256
  of its db/predictions.duckdb. Next (Michael): review, commit, then REPORT §10.

## Earlier — 2026-12-06

- **2026-12-06, repair recorded per stock + archive verified field by field, UNCOMMITTED on
  methodology-rebuild** (on top of 2705f77; nothing merged, pushed, deployed, mailed;
  canonical DBs, reference, snapshot, output/ parquets unchanged). Write-up:
  `output/fixes_2026_12_06/REPORT.md` (§9 = production repair procedure, supersedes Dec 3b
  §6; §10 = commit message). (1) `price_repaired_stocks`: a stock is repaired only when its
  own reconciliation from ≤ 2026-02-09 succeeds; unrepaired stocks (AES: no Yahoo data; 22
  inactive) get the repair window on every run, their outcomes are withheld
  (`unavailable_price_unrepaired`) and an active one's call is Unscored. The `price_repairs`
  marker now only means "the run happened". (2) `archive_state`: a call is recorded only by
  this generation's row re-hashed from its fields + artifact + receipt published_at, or an
  identical call published EARLIER; a mismatch makes archive exit 3 (nothing written) and
  check-live refuse. Revalidated: 480 repaired stocks identical to Dec 3; AES Normal →
  Unscored. Tests 814 pass + the 2 known DOC failures. Next (Michael): review, commit, merge
  master into rebuild, run the repair on the droplet per REPORT §9.

## Earlier — 2026-12-03 (second task)

- **2026-12-03 (second task of the day), two more safeguards, UNCOMMITTED on
  methodology-rebuild** (on top of the 2026-12-03 fixes below; nothing merged, pushed,
  deployed, mailed; canonical DBs, reference, snapshot, output/ parquets unchanged). Write-up:
  `output/fixes_2026_12_03b/REPORT.md`. (1) `generation check-live` now passes only when the
  live generation is PROVEN recorded (dir here, files = manifest, valid receipt bound to it,
  archived.json naming it, every published call in the archive) or `--none` (droplet says no
  pointer). Workflow: unreadable pointer stops (exit 5); receipt.json + archived.json copied
  to the droplet's generation dir; `receipt --recovery` writes a late receipt (published_at =
  confirmation time, never mailed). (2) Price basis factor needs 3 agreeing common sessions
  (tol 5e-4) else stock left unchanged + `price_integrity_issues` row → stage 2 refuses;
  ordinary ingestion refuses the legacy DB (`PriceRepairRequired`) until the repair marker
  (`price_repairs`). **The repair is now `since="2026-02-09"`** (Feb 11 would be refused for
  26 stocks — Feb 12/13 are old yfinance appends on another basis); revalidated = Dec 3
  results within 2.6e-7. Tests 785 pass + the 2 known DOC failures. Next (Michael): review,
  commit (messages in REPORT.md §8), merge master into rebuild, production procedure in
  REPORT.md §6 (supersedes the Dec 3 one).

## Earlier — 2026-12-03

- **2026-12-03, four pre-merge fixes on methodology-rebuild (UNCOMMITTED; nothing merged,
  pushed, deployed, mailed; canonical DBs, reference, snapshot, output/ parquets unchanged —
  hashes in `output/fixes_2026_12_03/`).** Full write-up: `output/fixes_2026_12_03/REPORT.md`.
  (A1) archive_calls has no age limit for a verified generation — labelled RECOVERY, keeps the
  receipt's published_at; digest keeps 24 h. (A2) reporting window decided once at
  `generation build` from the NY date, frozen in manifest.json, receipt stores the manifest
  SHA-256, archive + digest read it via `generation.resolve_window`; retry options may only
  restate it; no-window generations refused. Found + fixed: a `--weeks 2` window published
  the Saturday in its middle (`in_work_week_window`). `work_week_window` defaults to NY date.
  (B4) price ingestion stores only completed sessions (`time_utilities.last_completed_session`:
  close + 2 h, NYSE calendar) and validates provider rows (`validate_fresh_closes`). (B3) repair
  `since="2026-02-11"` revalidated on disposable copies (audit file §8): matches Nov 29;
  BKNG HA→Elevated, MNST Elevated→Normal; AES (active) gets no yfinance data — unrepaired.
  **Hazard found:** the repair must run BEFORE the first routine reconciling run on the
  production DB (a window starting on a mid-session close bakes it in: 164 stocks, up to 4%).
  Tests 721 pass + the 2 known DOC 2023-02-07 failures (unchanged). Next (Michael): review,
  commit A then B (messages in REPORT.md §9), merge master (8391e42) into rebuild, then the
  merge/deploy + production repair procedure in REPORT.md §7 (superseded later that day: since Feb 9).

## Earlier — 2026-11-08 to 2026-11-29, master branch (0.3.1 weekly runs)

Written on master and merged into methodology-rebuild on 2026-12-11; kept as written.
Status in the rebuilt code: the intraday close is fixed (only completed sessions are stored,
Dec 3); the stale chart is fixed (stage 5 writes the dashboard parquets first); a call can no
longer be archived after its announcement (the archive records events on or after the NY day of
publication and the track record requires publication before the announcement); results come
from archived calls (`analysis/last_week_results.py`, `analysis/chart_last_week.py`). The CRWD
2026-11-23 row is kept in the archive as published, void like every 0.3.1 call. The side files
named below (`social_media_strategy.md` etc.) were condensed out of the rebuild's memory on
2026-09-29; they remain in git history.

### 2026-11-29 — X posts: results for Nov 23 week + radar for Nov 30 week

- Pipeline had already run Sun Nov 29 20:48 (prices thru Fri Nov 27, calls saved, run_week 11-23).
- Results scored from frozen `predictions` rows (Nov 23 batch) against **yfinance closes**, not DB:
  DB's Nov 23 bar is the intraday-price bug (HPE 47.78 vs 48.02, CRWD 204.78 vs 208.97). The
  auto `last_week_results.txt` is wrong because of it (HPE "ERN +16.8%" is a pre-report run-up).
- 3d from last pre-announcement close: HA DELL +7.3, WDAY +1.5; Elev HPQ +15.1, HPE -11.0
  (-16.3 d1), ADSK -1.5; Normal ADI -8.6 (-17.4 d1), DLTR +6.8 (+11.2 d1), BBY 7.4, J -7.0,
  DE 6.6, MDT -5.3, SJM -4.5, A 2.3. 8%+: Elev 2/3, HA 0/2, Normal 1/8. **CRWD left out** (call
  logged after it reported).
- CPRT's Nov 19 date was wrong; the real date is Dec 1 BMO, so the earlier "CPRT +0.7%" result was not an earnings move.
- This week: HA ULTA, NTAP★, CRM★; Elev COO, CPRT. Drafts in session scratchpad (not durable).
- Still open: the frozen-call results tool (todo.txt), the intraday-close fix, the save_predictions `announce_ts_ny > now` fix.

### 2026-11-23 — Weekly run (week of Nov 23) + X posts; two integrity bugs found, NOT fixed

- Ran `main.py` (yfinance ingest) Mon ~14:00 ET, market open. Exit 0. Wrote ≤140-char X threads
  (radar + last-week results) to scratchpad; user posts them by hand.
- **Results must come from frozen calls, not a re-score.** `analysis/last_week_results.py` reads
  tiers from the CURRENT full_df. The right source is `predictions_first_call` joined to prices,
  anchored on the last close BEFORE `announce_ts_ny` (BMO -> prior close). The model's own
  `reaction_3d` anchors on close(earnings_date), so it MISSES the day-0 move of every BMO reporter
  (TSN +8.7% showed as +1.9%). Scratch script did this; user's todo.txt asks for it as a real tool.
- **BUG: intraday price stored as the close.** A run during market hours inserts today's partial
  price and the insert-only ingest never corrects it. Nov 16 rows are wrong (TSN 62.67 vs 63.95,
  INTU 348.02 vs 345.56); Nov 23 rows will be too. Fix: skip/overwrite today's bar if market open.
- **BUG: post-announcement call recorded.** CRWD reported 2026-11-23 pre-market (05:00, EPS in DB,
  -10.7% intraday) and was scored + saved to `predictions.duckdb` the same afternoon as High Alert.
  save_predictions clamps to `>= today`, should be `announce_ts_ny > now`. Row not deleted — user's call.
- Last week (frozen 0.3.1 calls, thru Fri Nov 20, SPY -8.6% that week): High Alert NVDA -19.3%,
  WSM -15.2%, PANW +6.4% (3/3 >=5%, 2/3 >=8%); Elevated KEYS -7.1%, CPRT +0.7%; Normal misses
  INTU -12.8%, TSN +8.7%, TJX +8.0%.
- Marketing rules: `marketing/positioning.md` (Jul) supersedes the stricter Jun
  `social_media_strategy.md` — Breakwater name + historical base rates are allowed.

### 2026-11-08 — Weekly run (week of Nov 9); stale-chart bug fixed in stage5

- **Bug fixed (uncommitted at time of writing):** `pipeline/stage5.py` called
  `generate_weekly_earnings_chart()` BEFORE `generate_streamlit_df()`, but the chart reads
  `output/upcoming_df.parquet`, which that call writes, so every published weekly chart was
  drawn from the PREVIOUS run's upcoming_df. Visible symptom this week: the chart showed TECH (which
  had already reported Nov 6) and left out TDG, with percentiles off by about 1. The chart call now runs after
  the export. Any chart already posted from an earlier run may have used week-old data.
- **Hazard:** do NOT call `generate_weekly_earnings_chart()` standalone in a fresh process.
  Its table writes call `get_run_output_dir()`, which rmtree's today's `output_<date>/` on
  first call per process, wiping the PDFs, recent_calls.json and the PNG it just saved. I did this
  by accident; recovered by re-running stages 2-5. `social_media_strategy.md`'s
  "run report/chart_weekly.py" step is stale (the file is `analysis/chart_weekly.py`) and dangerous.
- This run did `main.py` + a stage 2-5 rescore only. NOT done: droplet parquet push,
  recent_calls.json push, weekly digest email (the rest of `scripts/full_workflow.sh`).

## Earlier — 2026-10-20

- **2026-10-20, master weekly run + new results chart (UNCOMMITTED on methodology-rebuild).**
  Ran `scripts/full_workflow.sh` on master (Michael ran it; the auto-mode classifier blocks
  Claude from droplet deploys/reads). First attempt died in stage 5: master draws the weekly
  chart BEFORE rewriting upcoming_df.parquet, so after a rebuild run it reads the Model B
  file (no `peer_percentile`). Fix without code: regenerate master's dashboard parquets from
  full_df first. Second run published 0.3.1 (13 HA incl. NFLX/TSLA/META), digest to 1
  subscriber; Michael committed master `820fd97` (172 archived 0.3.1 rows + master
  .gitignore now ignores vendor/Benzinga/snapshots). Master's results chart showed legacy
  (wrong for BMO) moves — e.g. JNJ +2.8% vs corrected −4.0% — so it was not posted.
  New `analysis/chart_last_week.py` (Michael: archived 0.4.0 calls only, sorted by SIZE of
  corrected move, public on X): y = |reaction_3d_anchored|, label signed, tier colour as
  published, unmeasurable events named under the chart, no tally; drawn by
  `last_week_results` (txt stays internal). Draws nothing until 0.4.0 calls are archived.
  Suite 619 pass. Backups: `output/backups/2026-10-20_pre_master_run/` (rebuild outputs +
  DBs before the master run), `output/backups/2026-10-20_master_run/` (master's parquets);
  output/ parquets restored to the rebuild's Oct 14 versions (announcement-timing tests
  fail on master's full_df). Open: FDX shows an Oct 12 report (AMC) — check the date;
  Monday runs can't measure Thu-AMC/Fri events yet.

## Earlier — 2026-10-15

- **2026-10-15, still UNCOMMITTED (same change set as 10-14 + these):** digest real send needs
  `--generation` and reads calls + PDF reports from the verified bundle (reports now frozen
  into generations); `publishing.generation check-live` blocks replacing a live generation
  without receipt/`archived.json` (exit 5, prints recovery for the SAME generation); activation
  removes the old flat parquets on the droplet. Price repair validated on disposable copies
  (`output/audit_2026-10-15/repair/`, audit file §6): matches dry run except inactive POOL/TAP
  (not fetched); MNST → Normal is the only live tier change; reference identical; rerun-safe.
  Suite 612 + 20. Live DB/archive/snapshot hashes unchanged.

- **2026-10-14 (audit remediation), UNCOMMITTED on top of 30d6675** (merge of a2159de,
  pushed): independent GPT-6.1 audit said Not ready (H1–H4). Measured first
  (`audit/INDEPENDENT_AUDIT_REMEDIATION_2026-10-14.md`; diagnostics in gitignored
  `output/audit_2026-10-14/`): H4 verified only post-Feb-2026 (MNST 2026-08-06 −51.7% → true
  −3.3%; MNST pending Elevated→Normal once repaired), reference untouched; May 19–21 2026
  market-wide hole (global-max ingestion); 317 catalog events silently dropped; 40 pending
  calls showed previous-report IV. Fixed: publication generations + receipt + atomic pointer
  (publishing/generation.py, full_workflow.sh), append-only archive keyed by generation with
  published_at/revision, announcement-time eligibility, generation-keyed dashboard
  (streamlit_dash/data.py), price reconciliation in ingestion, catalog event identities, IV
  matching, refit A0 from snapshot, readme release wording, deploy-test false positive.
  Model B values unchanged on all 46,207 prior events. Suite 604 + 20. Canonical DB migrated
  → `0dfae6cd…` (63 rows identical, all void). NOT done (Michael's call): run the price repair
  `incremental_ingest_all_prices_yf(con, since="2026-02-11")` on the droplet DB; deploy
  dashboard code + first generation together. Backups: `output/backups/2026-10-14_*`.

- **2026-10-13 (later), UNCOMMITTED:** (1) Pinned snapshot `scoring/model_b_snapshot.py` →
  gitignored read-only `data/snapshots/model_b_0.4.0_20260928/` (approved events
  `556f4797…`, session grid ≤ 2026-09-28, refit oracle), SHA-256 pinned in the module; copy
  in `output/backups_2026-10-13/snapshots_copy/`. Exact checks (`testing/test_model_b_snapshot.py`,
  equivalence tests, `--check`) read it; `--live` = drift report on output/. (2) Self-migration
  voids every 0.3.1 call (reason `LEGACY_0_3_1_VOID_REASON`, + stale-score note where
  score_asof_date is NULL); published values untouched. (3) `track_record_select()` /
  `read_track_record()` in db_utilities: readers compute the track record from the table,
  never the stored view. Canonical DB `9f98383f…`: 63 rows, all void, track record 0.
  Suite 567 + 19, scores identical before/after. 2026-10-14: snapshot provenance and the
  fresh-clone rule (6 exact tests skip without the private folder) documented in the module
  + CLAUDE.md; audit plan backups now point at output/backups/. 16 files staged by name for
  Michael's commit. Next: re-check origin/master (still a2159de, DB blob 083a7835 = the 35
  reconciled rows on 2026-10-14), merge origin/master INTO methodology-rebuild (keep our
  predictions.duckdb, keep save_predictions.py deleted), verify, push this branch only.
- **2026-10-13:** Model B 0.4.0 is COMMITTED locally as `5cc7e64` (2026-10-12, not pushed;
  origin/methodology-rebuild = a7edae6). Master `a2159de` (Oct 12) = NameError fix in the
  old save_predictions (already absent from publishing/archive_calls.py — nothing to port)
  + 25 published 0.3.1 calls (asof 2026-10-12, git_commit 8fcf3b7, all Normal). Predictions
  DB merged: 63 rows (10 preaudit voided, 28 Sept 0.3.1, 25 Oct-12 0.3.1 unvoided), every
  original value kept, self-migration applied (track_record view had been stale: returned
  20 0.3.1 calls; now 0). New hash `cc33b337…` — UNCOMMITTED. Backups of every version:
  `output/backups_2026-10-13/2026-10-13_db_reconcile/` (moved there from ~ on request). Both open points from this were
  resolved later the same day (entry above): all 0.3.1 calls voided; the data-dependent
  tests (5 droplet date corrections → live reference n 20,493 vs frozen 20,491; pending
  cutoffs follow the price horizon) now run on the pinned snapshot.
- Model B is productionized as 0.4.0 on `methodology-rebuild` (Michael commits). `scoring/model_b.py`: mean prior `abs_reaction_3d_anchored` (status available,
  endpoint <= call cutoff = last session before the report-week Monday), >= 8 priors else
  Unscored; `risk_score` = Breakwater Risk Percentile vs frozen `scoring/model_b_reference.json`
  (2014–2025, n 20,491, checksummed); tiers HA >= 90 / Elevated 80–90 / Normal / Unscored.
- Pipeline: stage3 = daily prep only → `build_pipeline_event_frame` → stage4 Model B →
  stage5. Legacy scorer, lift, HC, drift/surprise flags, 73/79, incremental path,
  scoring_slice, results_check DELETED. Restored on request (not on the pipeline path):
  scoring_features.py (self-contained: event_features cores + 73/79/lift constants
  inlined; test-guarded off the pipeline path),
  pre_earnings_sector_features.py, chart_results.py; backtesting.py + calibration.py marked as
  candidates for a Model B update.
- Equivalence with the frozen refit: exact on all 46,200 events (cutoff, n_prior, signal
  bit-identical); OOF AUC 0.715 / 2026 0.717 reproduced (`analysis/model_b_validation/`).
- Predictions DB: + `model_b_hist_mean_abs`, `model_b_n_prior`; `predictions_track_record`
  = first 0.4.0 call per event only (`config.TRACK_RECORD_MODEL_VERSIONS`). Old 41 rows
  untouched. `BREAKWATER_PREDICTIONS_DB` redirects validation runs. Canonical hash still
  `112b9c13…`.
- Tests: `testing` 483 pass 0 skip; `analysis/model_b_validation/tests` +
  `analysis/model_c_refit/tests` 19 pass.
- **Open, Michael's call:** commit/merge; droplet runs master's dashboard, which will break
  on the new parquet columns until master is updated (don't push parquets from this branch
  before merging); archive `analysis/model_c_refit/` + `model_b_validation/` evidence;
  `testing/metric_testing.py` + `testing_functions.py` left untouched but now read columns
  full_df no longer has; dashboard "Retro-scored history" tab shows retro calls vs outcomes
  — decide whether that belongs on the public dashboard.
- 2026-10-04 later: lists ordered by `sort_by_risk` (raw signal, not percentile); public
  dashboard has no retro-scored history (history parquet = corrected reactions only);
  `scripts/deploy_guard.sh` blocks publishing from non-master (exit 3). metric_testing.py
  rewritten and testing_functions.py adapted to Model B (nothing removed; Michael's call),
  covered by testing/test_evaluation_tools.py. Findings: Model B's corr is between-stock
  (0.88) not within-stock (-0.08); vol-only top decile hit 0.33 vs B 0.44; Unscored hit 0.26.
- 2026-10-06: scoring != publishing != archival. `run_pipeline`/stage 5 never write the
  prediction archive. Only `python -m publishing.archive_calls --published` (master only,
  calls file < 24h old) writes db/predictions.duckdb, run by full_workflow.sh right after the
  dashboard push; it archives the pushed upcoming_df.parquet. Scratch via
  BREAKWATER_PREDICTIONS_DB anywhere. Digest re-checks branch before a real send.
  backtesting.py + calibration.py migrated to Model B (Michael chose migrate over delete).
  Unscored labelled "insufficient history — not low risk" everywhere (UNSCORED_NOTE).
  Model B scope note (cross-sectional, not quarter timing) in model_b.py + CLAUDE.md.
  Tests 547 + 19. Canonical hash 112b9c13… unchanged; backup in output/model_b_validation/.
- **Never `git add -A` / `git add .`**: 16 GB of licensed vendor data sits in `data/vendor/`.
- Not fixed, outside scope: renamed tickers' new symbols (BNY, ECHO) are `active` but have
  no price rows, so they get no upcoming call.

## Retracted figures — do not reuse

Any lift, hit rate or capture figure in an entry dated **before 2026-09-05** (4.5x, 4.49x,
3.7x, 3.72x, 4.8x, 4.93x, 40%, 52%, 56.8%, 6.9% base, "15 years OOS", "stable 2015-2025")
was measured on the legacy target, which mismeasures BMO events. They are kept only so the
history reads straight. `audit/PHASE0_AUDIT_REV2.md` is the authority; CLAUDE.md lists the
verified replacements.

---

## 2026-10-04 — Model B productionized as 0.4.0 (uncommitted)

- New: `scoring/model_b.py`, `scoring/model_b_reference.json`,
  `scoring/build_model_b_reference.py` (`--check` rebuilds + diffs), `testing/test_model_b.py`,
  `testing/test_predictions_db.py`, `analysis/model_b_validation/` (validate.py + tests; reads
  the refit oracle, research only).
- Rewritten: pipeline (stage3/4/5, events.py, pipeline.py `ingest=` flag), PDF (template,
  report_builder, chart = corrected reactions only, recommendations_builder = all customer
  wording), calendar, dashboard + export, digest, weekly chart (80/90 zones; now runs after the
  parquet export — it used to plot the previous run's file), save_predictions, last_week_results
  (archived 0.4.0 calls vs corrected outcomes, internal text only), track record generator
  (still paused; reads only 0.4.0 archive calls), predictions_range, config (0.4.0), readme,
  CLAUDE.md, marketing wording.
- Band behaviour (fixed reference bands, descriptive): OOF 2017–2025 HA 10.3% of events (hit
  0.441, capture 0.253), HA+E capture 0.426; 2026 HA 12.5% (hit 0.520). Alert share drifts up
  with the market (9.6% 2017 → 12.0% 2025 → 12.5% 2026). AMC HA share 17.9% vs BMO 4.7%.
- Scratch run 2026-10-04 (prices to 2026-09-28): 485 pending, 57 HA / 72 E / 352 N / 4
  Unscored (BRK-B, PSKY, Q, SNDK). Week of Oct 5: STZ 75, DAL 60, PEP 12 (all Normal).
- Trap: `git rm` stages deletions — use plain `rm`; Michael stages and commits.

## 2026-10-03 — Model C refit on the production event frame (uncommitted)

`analysis/model_c_refit/` (SPEC.md written before outcomes, frame/model/evaluate, 17 tests in
`tests/`, run explicitly — not under `testing/`); outputs `output/model_c_refit/`.
- Sample: 25,983 labelled → 21,927 common (2014–2026, ≥ 8 usable priors; vol never missing,
  always the exact cutoff row). 1,382 dropped for short history (612 in 2014).
- vs archived: 97 archived events were ±1-day vendor matches (production has no timestamp);
  315 production events have a yfinance timestamp the archived run lacked; 102 are the
  date-correction refresh. On 15,795 shared OOF rows: identical AUCs.
- Candidate fit (endpoint < 2026-01-01, n 20,491): intercept −1.8303, z_hist 0.7513, z_vol
  0.2707; means −3.238277 / −4.209207, stds 0.443920 / 0.458417. NOT deployed.

## 2026-10-03 — Clean non-Model-C integration built on `methodology-rebuild` (uncommitted)

- Reset `methodology-rebuild` to master `8fcf3b7`; restored 28 files wholesale from the
  archive tag, 6 selective patches (`.gitignore` first, `test_event_frame.py` minus the 2
  dead golden tests + 2 new calendar tests, `calendar_builder.py` with master's fallback
  for the dashboard export, readme, CLAUDE.md, this file), new
  `testing/test_production_guards.py`, `config.py` comment, 15 deletions.
- Predictions: fresh DB merged by `(stock, earnings_date, prediction_asof_date)`; 0
  conflicts; 38 rows = every master and rebuild key.
- Validation re-score ran with the predictions path overridden to a scratch copy; the
  canonical DB hash was unchanged (`112b9c13…`). Calendar renders, reports use pending
  rows, the track record stays paused, `full_workflow.sh` step 4 skips cleanly.
- Before commit: lift removed from every customer surface (P4.1), with
  `testing/test_customer_outputs.py`; `build_event_frame(..., active_stocks=...)` drops
  pending rows for inactive stocks, supplied by `load_pipeline_active_stocks()`; config
  and scoring comments relabelled as retracted legacy settings.
- Then: no performance figure on any public surface. PDF High Conviction badge keeps its label
  only (58.6% removed); readme and all marketing docs publish no hit rate or lift (1.91x /
  2.46x / 45.5% gone) until the replacement model is audited. Audit-era figures stay only in
  CLAUDE.md and `audit/PHASE0_AUDIT_REV2.md` as history. Suite 475 pass, 0 skip.

## 2026-10-03 — Final branch inventory for the merge (uncommitted)

`audit/FINAL_BRANCH_INVENTORY.md`: all 186 files in `master...methodology-rebuild`
classified. A 30 keep/production, B 3 keep/docs (PHASE0_AUDIT_REV2, BENZINGA_EARNINGS_AUDIT,
phase3_refit/RESULTS), C 135 archive-only, D 15 stay deleted, E 3 (predictions_range CLI).
- The pipeline imports nothing from `research/` or `audit/`. Only the two one-time
  `backfills/build_*.py` builders import research, and they are archive-only.
- Every weekly call since 2026-09-06 (28 in `db/predictions.duckdb`) was written by
  rebuild-branch commits: `full_workflow.sh` runs locally from this folder. Only the
  droplet runs master.
- Master still shows the retracted 4.78× (report) and 5.8× (readme), has no track-record
  pause, and still ships one-event-stale calls. None of those fixes needs Model C.
- Model C's numbers were measured on the research reaction data (raw Benzinga ±1 day,
  weekend timestamps moved to a trading day), not on production's `events_df`
  (exact-date DB timestamps, no date moving). Must be refit/re-measured before shipping.
- Open decisions (user's): which frame to fit Model C on; merge the non-Model-C fixes to
  master first?; keep predictions.duckdb in git; keep predictions_range; where future
  research lives (branch from the tag recommended).

## 2026-10-03 — Point-in-time XBRL fundamentals vs Model C: NO USEFUL VALUE (uncommitted)

`research/fundamentals/` + `testing/test_fundamentals.py`; outputs `output/fundamentals/`.
- Source: SEC Company Facts snapshot `sec_20261002T213221Z` (515 CIKs = pilot chains) in
  gitignored `data/vendor/sec/xbrl_snapshots/`. Company Facts lists each value once per
  filing (accn + filed) -> use only facts whose accn IS the quarter's original 10-Q/10-K.
  YoY uses the same filing's comparative column (AES 2016 Q2: $3,229M as filed, $2,452M
  restated later — the restatement never reaches 2016). Q4 = FY - Q3 9M YTD; CFO only TTM.
- Coverage (2017-25): revenue vol 92%, margin 73% (no OI line: most banks/REITs, half of
  Energy), leverage 99.6%, accruals 92%, working capital 82%, inventory 56% (not used).
  Info is 84 days old at the call (period ended 115 days before).
- Audit: 40 events, 325 filings re-read from EDGAR XBRL instances: 7,923/7,924 values agree,
  360/360 features recomputed. SEC `reportDate` wrong for 0.4% of records (left missing).
- Every Δ top-10% capture within ±0.31 pt, all CIs cross 0; size alone adds nothing;
  2026 (frozen compact + margin) same. Within-C-decile AUC 0.47-0.53.
- Traps: Company Facts `filed` can be a day later than submissions -> known_at = max.
  Combined filings (EQR, LNT) carry several dei registrant names; use the undimensioned one.

## 2026-10-03 — SEC features vs Model C: NO USEFUL VALUE (uncommitted)

`research/sec_features/` + `testing/test_sec_features.py`; outputs `output/sec_features/`.
- **Current corrected frame** = Phase 3's frame rebuilt by Phase 3's own code on the
  date-corrected full_df (`frame.py` → `output/sec_features/feature_frame_current.parquet`);
  `sec_filings_pilot/paths.FEATURE_FRAME` now points there. Refresh vs pilot: 0 changed info
  sets; +110 events (the 103 corrected dates had never matched timing before).
- Source = previous Breakwater event's Item 2.02 8-K, lowest EX-99 (97.3% of events have
  both previous and second-prior). 40/40 matched correctly.
- Gates (before outcomes): guidance_present FAILED twice (rules can't read outlook sections:
  tables, "±", "raises outlook" beside "high end of guidance") → dropped; widths cover 24%
  → dropped; uncertainty dictionary 47% noise (passed barely, safe-harbour lists).
- 2017-2025, 15,777 events: every Δ top-10/20 capture within ±0.4 pt, all CIs cross 0;
  AUC Δ <= +0.001. 2026 holdout (1,357): C+compact and C+8K pick the SAME top 10% as C.
  Post hoc: every feature AUC 0.475-0.513 within C deciles; 8-K counts = size echo.
- Direction source data kept (raise/lower/reaffirm counts, demand/margin/inventory) in
  `output/sec_features/releases.parquet`, not evaluated.
- Trap: SECClient now has a thread lock; bulk fetch uses min_interval 0.125 (8/s), 6 threads.

## 2026-10-02 — SEC filings feasibility pilot (uncommitted)

`research/sec_filings_pilot/` + `testing/test_sec_filings.py`; raw SEC data in gitignored
`data/vendor/sec/` (snapshot `sec_20261002T165536Z`, sha `73ff61a5…`), tables in
`output/sec_filings_pilot/`. No outcome read, nothing computed from text.
- **SEC's submissions-JSON `acceptanceDateTime` is wrong for ~22% of filers** (JPM, AAPL:
  shifted one extra UTC offset; old CIKs: NY time with a Z). Index page "Accepted" and
  `.hdr.sgml` agree and are NY time. Rule: filing date < cutoff date, or same day with a
  verified index time <= the NYSE close. Never use the JSON field for eligibility.
- Population = Phase 3 frame, BMO/AMC, 2014-2026: 22,837 events / 482 stocks. 99.8% have
  a prior 10-Q/10-K (median 84 days old); ~80% have >=1 8-K after it; 0 release 8-Ks leak.
- 14 hand-verified CIK chains (GOOGL, MDT, AVGO, STE, DD, CI, DIS, TPL, APA, APO, BG, BLK,
  XOM — ExxonMobil Holdings 2026-07-01 — and GOOG). The 21 Benzinga hazard tickers are not
  in the population (no timing); LIN/DOW/DOC would need work.
- Corpus that events use: ~6 GB gzip / ~10 GB text, ~182k requests (~25 h at the measured
  ~2 req/s, one connection). All 241 sampled documents parsed; every 2.02 8-K has an EX-99
  release. Trap: SEC requests need `SEC_USER_AGENT` exported in the shell.

## 2026-10-02 — Confirmatory options test: checked, cannot run yet (uncommitted)

- No professional options data exists (nothing in `data/vendor/` beyond DoltHub/Benzinga),
  so the test was NOT run. DoltHub must not stand in: the pre-registration forbids reusing
  the pilot's sample as evidence.
- Population re-counted: matches PREREGISTRATION.md exactly (2014-2025 = 20,309).
- Fixed in `core.py` (no data seen): covering expiry was picked from the *cleaned* chain,
  so an expiry whose quotes all failed silently became a later one (pilot uses the raw
  chain). Duplicate contracts now raise. +2 tests; suite 662 pass, 2 skip.
- Still to write once data exists: vendor adapter, population/coverage audit (incl. the
  ">5% of selected pairs fail filters" check), chain-internal fallback, staleness-3
  robustness, walk-forward + bootstrap + decision rule (reuse `options_pilot/evaluate.py`).
- First test year 2015 needs >=1,000 covered training rows of only 1,084 (2013+2014):
  ~92% coverage of 2014, else it slips to 2016 and power drops.

## 2026-09-30 — Historical options pilot: WEAK / UNCERTAIN VALUE (uncommitted)

`research/options_pilot/` (PREREGISTRATION.md + Amendments 1–2, RESULTS.md), 30 tests in
`testing/test_options_pilot.py`, outputs `output/options_pilot/`, raw cache in gitignored
`data/vendor/dolthub_options/`.
- Source: DoltHub `post-no-preference/options`, pinned `AS OF 1ug5hqta1o786faoh8fv89q7grrd00jj`,
  CC BY-SA, provenance undocumented (no README). 2019-02 on; 2019 weekly Saturday-dated,
  2020–mid-2024 Mon/Wed/Fri, then daily. Near-money chains only; nearest covering expiry a
  median 14 days out. API caps results at 1,000 rows; aggregates time out; only
  `(date, act_symbol)` lookups and `date > X ORDER BY date LIMIT 1` seeks are fast.
- Symbols are point-in-time (FB→META etc.; 17 renames mapped, switch = day after the old
  symbol's last row). The source lags renames by days-months. Class shares dot-spelled.
- Matched 13,042/14,035 events; ≤1 session stale 80.7%. The vh-date calendar missed
  option_chain dates 2023-11-16..24 (fixed: union calendar; 20 events re-matched).
- Main tier ≤1 session, test 2021–2025, 8,241 events. C AUC 0.707 → **C + expected move
  0.720** (+0.013 [+0.008, +0.020]); **top-20% capture +1.8 pt [+0.5, +3.6]** — first
  new input in any phase to move top-of-ranking capture with CI > 0. Top-10% +0.7 pt, CI
  crosses 0. AUC up only 3/5 years; gain mostly BMO. ATM IV adds nothing beyond EM; skew,
  term structure, IV-vs-own-history add nothing (compact set is worse than EM+IV).
- Frozen winner C+EM; 2026 holdout (1,326): same sign on every metric (AUC +0.010,
  top-10% capture +1.5 pt), all CIs cross zero.
- Covered sample is HARDER for C than uncovered (0.706 vs 0.788 AUC): not selection.
- Traps: research/ may not import duckdb (vendor guard test); `pkill -f` on a pattern that
  appears in the same bash command kills that command too — use `pkill -f "a[.]b"`.

## 2026-09-29 — IV snapshots use the live price (master 8fcf3b7)

- Was using the prior close all day. Now the live price from the options chain, retried
  via `fast_info`, else skip. **Never fall back to the stored close.**
- TMO/WAT were skipped by the old strike rule (holes in Yahoo's put list); fixed.

## 2026-09-29 — Repo cleanup: memory, branches, IV fix

- Memory folded from 1,304 lines + 7 side files into this one file (dated entries kept).
- Deleted branches `announce-timing-on-master`, `fix-earnings-dates` and the
  `breakwater-ivfix` worktree. CLAUDE.md now has the two-branch rule and makes the brain
  suggest-only.
- IV fix on master (`26b9ef8`): no runs when NYSE is closed, ATM strike quoted on both
  sides within 10% of price, skip reasons logged, `join_iv` drops snapshots whose expiry
  precedes the current earnings date (745 of 21,331 rows). Deleted 408 Labor Day rows on
  the droplet (backup parquet in its `backfills/`); it had no Juneteenth rows.
- Merge conflict notes: kept the rebuild's `load_announcement_timing`; the vendor guard
  test now allows exactly the `'massive_benzinga:'` provenance label (master's date
  cleanup compares it).
- CLAUDE.md corrections: `main.py` runs `incremental=True` (since 2026-08-15); stage 3/4
  incremental modes are dead code; functions don't copy their input.

## 2026-09-29 — Late earnings dates corrected on the droplet

- master 83b9fbe: `apply_date_corrections.py` + cleanup keeps the row whose date an
  observed announcement backs (Benzinga > yfinance > later date). Pulled on droplet.
- All 103 corrections applied (KO 2026-02-17 -> 02-10, PEP 2025-02-24 -> 02-04,
  AZO 2024-06-07 -> 05-21); 0 duplicate pairs; timed rows 26,554 -> 26,657.
- Only fixed where Benzinga AND yfinance agree (2021+). Left alone: 242 older
  Benzinga-only disputes (Benzinga pre-2020 is sometimes filing dates / other companies)
  and DOC's history (ticker taken over by Healthpeak).
- Stray `next_earnings_df.csv` untracked in the droplet repo folder.

## 2026-09-29 — Timestamp history verified

- Droplet after the 06:00 ingest: 26,554 timestamped of 47,503 (+8 vs local, nothing lost).
- Local: 25,508 Benzinga rows, 482 stocks, 2011-2026. Matches
  `data/vendor/announcement_seed_earnings_20260910T180412Z.parquet` except 7 pending
  events refreshed by yfinance (same BMO/AMC window). `events_df`: 25,883 of 45,713
  completed events anchored.
- The old "production DB has ~250 timestamps" blocker is resolved.

## 2026-09-29 — IV/EPS collection health check (droplet, data Aug 28 - Sep 28)

- Usable IV data starts 2026-08-28 (4 runs/day since). EPS since 2026-08-10.
- Every weekday Aug 28-Sep 28 has all 4 IV hours + the EPS run. No crashes, duplicates
  or nulls. Only failure: EPS 2026-09-09 lost OMC + LRCX (Yahoo rate limit).
- **Problems found, not fixed (need user decision):**
  1. Runs went ahead on Labor Day 2026-09-07 → 408 IV rows of stale quotes. No holiday check.
  2. `current_price` = the PRIOR day's close from the DB for all 4 runs; ATM strike and
     `expected_move_pct` use it, not a live price.
  3. Earnings dates that move after a snapshot: 1,497 IV rows (9%) carry an old date;
     526 rows / 14 stocks (ACN BSX DAL FDS FDX JBL MU QCOM REGN SO SYF TMUS TRV VZ) used
     an expiry BEFORE the real date, so that IV does not cover the event. EPS: 433 rows.
  4. 28 stocks never get an IV row (TMO, EA, BIIB, NVR, ECL, WAT, AVB, IEX, ...): no
     expiries, or a thin chain with no matching ATM put. Skip reasons are not logged.
  5. WRONG, retracted same day: both tables DO have unique indexes (`iv_snapshots_uq`,
     `eps_estimates_uq`; they show in duckdb_indexes(), not duckdb_constraints()), so
     `ON CONFLICT DO NOTHING` works.

## 2026-09-28 — Announcement times loaded into the droplet DB

- Why it had to be done on the droplet: `full_workflow.sh` rsyncs the droplet DB down
  and overwrites local, so anything loaded locally is wiped. Pushing a DB up is unsafe
  (six cron writers). User's decision: put the timing change on master, load the times
  into the droplet DB once.
- Master `5d82127` pulled on the droplet; `backfills/load_announcement_seed.py` filled
  26,543 (25,515 Benzinga + 1,028 yfinance). The seed is built here by
  `backfills/build_announcement_seed.py` (skips 214 off-by-one dates, 21 identity-hazard
  tickers). Loader is idempotent: a second run fills 0.
- Deploy window: outside the cron runs (06:00 UTC; weekdays 14:45-19:30 UTC).

## 2026-09-28 — Earnings dates on the wrong day (built, not committed/deployed)

- An EPS-backlog run (EARNINGS_RESULT_BACKFILL_DAYS=120, fixed missing EPS 124 → 6)
  inserted 102 rows duplicating existing events at a different date, e.g. KO 2026-02-10
  (yfinance, real) vs 2026-02-17 (stored AlphaVantage-era, late). The cleanup
  `clean_duplicate_earnings_from_db` keeps the LATER row, i.e. the wrong one; it ran
  2026-09-29 and KO is still on 02-17.
- Vs Benzinga (2013+, hazards excluded): 24,410 exact of 25,545; 230 off by 2-30 days
  (177 too late, 216 of them AlphaVantage rows ingested Feb 2026), 177 off by 1 day.
- Fix on branch `fix-earnings-dates` (off master): cleanup keeps Benzinga-timed > any-timed
  > later date (`_date_evidence`); `backfills/apply_date_corrections.py` (move/delete_old,
  idempotent); 179 tests pass. Here: `backfills/build_date_corrections.py` →
  `data/vendor/date_corrections_*.parquet`, **103 corrections**, only where Benzinga AND
  yfinance agree (Benzinga alone is too often wrong pre-2020: LOW 2014, TPL filing
  dates, CB = another company). So only 2021+ is fixed; 242 Benzinga-only candidates left
  alone. Simulated on a droplet copy: clean, 0 duplicate pairs left.
- DOC is still an identity hazard (keeps yfinance/Healthpeak history).

## 2026-09-28 — P3.2 + P3.3 refit: results, not promoted (uncommitted)

`research/phase3_refit/` + `testing/test_phase3_refit.py` → `output/phase3_refit/`.
Write-up in `RESULTS.md`, rules fixed in `PREREGISTRATION.md` first.

- Every feature at the real call time (last close before the report week's Monday).
  Walk-forward OOF 2017-2025, 15,870 events; 2026 YTD holdout 1,328.
- AUC: shipped 0.668, same formula on corrected history 0.706, B (history only) 0.712,
  **C = logistic(log mean prior corrected |r3|, log vol_30d) 0.723**. BMO AUC 0.616 → 0.691.
  2026 holdout: C 0.716 vs shipped 0.637.
- Top-20% capture +2.3pt vs shipped; at top 10% no model beats any other.
- Remove: the 12% cap (687 tied events), entropy (99.1% saturated), lift promotion (worse
  than flagging the same count by score, post hoc), High Conviction (-3.6pt vs rest of
  High Alert).
- Call-time vs eve: no difference. Window-specific calibration and per-window cuts: no gain.
- vol_30d makes flag volume follow the market (14.5-40%/yr); B stays flat at 20-26%.
  **Open product choice: B vs C.** Also open: coefficient source (Benzinga history vs
  yfinance 2020+; yfinance-only gives 2026 AUC 0.7125 vs 0.7131).

## 2026-09-24 — Phase 5B: free price/peer features exhausted (committed 04a5b9e)

`research/phase_5b_new_feature_testing/` (RESULTS.md, PREREGISTRATION.md).
- 29 features / 7 families vs structural + vol_30d (0.7097). Only single features beat
  it robustly, best is the sector peer reaction level (+0.006 AUC). **None improves
  top-10%/20% capture.** Post-hoc pair (+ idio vol): 0.7167, still no capture gain.
- Verdict: ~0.006 AUC left in free data vs ~0.054 from the timing fix. Next rational
  step is point-in-time historical options/analyst data — verify vintage before buying.

## 2026-09-24 — Phases 3-5: the model does not beat a one-line baseline (committed 177be6e)

- **The data got better, and that is the real asset.** Corrected anchoring moves
  P(|r| ≥ 8%) 0.118 → 0.189; 16% of BMO events flip their extreme label, 0.25% of AMC.
  The same baseline scores 0.648 on free data vs 0.702 on corrected history — ~5x any
  feature effect found anywhere.
- **The score adds nothing over its own input:** rho 0.9997 with the raw prior p75.
  Entropy clips to 1.0 on 97.1% of events, so score ≈ 85·min(p75/0.12, 1) + 15. Tier cuts:
  score 73 ↔ p75 ~8.2%, 79 ↔ ~9.0%. Plain expanding mean of prior |reaction| is best (0.7078).
- **Within a stock the score is below chance (0.43)** — it ranks companies, not quarters.
  (Expanding stats are mechanically anti-predictive within stock, so ~0.43 is near the null.)
- The original backtest compared features against each other, never against the raw
  history they are computed from. Different question, not a flawed test.
- BMO on corrected target + history (2019-2025): High Alert 126 → 566 events, hit 36.2%,
  lift 2.25x; still flags 3x fewer than AMC — a threshold problem, fixed in the refit.
- Other findings: the 0.12 ceiling flattens 649 events onto score 100 (ordering at the
  top decided by frame order); the entropy `ffill` reads a FUTURE event of a DIFFERENT
  ticker (nil after 2018, not nil pre-2015); `_missing_aware_lift` advances its global
  prior by row, so events see same-day outcomes; wrapping the score in a GBM loses 0.011
  AUC; pre-event realized vol is the only event-specific signal (+0.011); Benzinga
  expectation features are negative (-0.018, latest-vintage estimates).
- IV, expected move and analyst data have **zero historical coverage** — forward-only
  from 2026. The features most likely to carry quarter-level signal cannot be tested.

## 2026-09-10 — Benzinga source evaluation: accept with conditions

Write-up: `audit/BENZINGA_EARNINGS_AUDIT.md`. Snapshot `earnings_20260910T180412Z`,
`snapshot_sha256 17a5e76693c0c232…`. 296,334 records, raw pages in gitignored
`data/vendor/`, 48 tests in `testing/test_massive_earnings.py`.
1. **`date.desc` pagination silently loses 39%.** Completeness proved by re-acquiring
   year by year: identical 296,334 ids.
2. **`time` is NY local wall clock**, not the documented "EST" (tested against yfinance).
3. yfinance timestamps are hour-rounded, so exact-minute agreement is meaningless.
   Window agreement 99.63%; only 17 genuine contradictions.
4. **Ticker joins are unsafe** (BF-B, BRK-B spellings; company_name not point-in-time;
   SNDK reused). `00:00:00` = unknown (7.5%), never BMO.
- Usable timing: 91% by 2015, 99.8% from 2019; ≥80% of the universe has 28 prior timed
  events only at year end 2019.

## 2026-09-06 — Multi-week predictions (`analysis/predictions_range.py`)

- Model 0.3.1 as shipped, legacy target only (user's ask). History is a retro-score,
  not an archive. Upcoming is shown twice: current and `*_pre_audit` (the one-event-stale
  published call). **The NaN skipping is what is being reproduced — never "fix" it.**
- Writes `output/predictions/`, never `get_run_output_dir()`. Details in CLAUDE.md.

## 2026-09-05 — Phase 2: announcement timing + parallel anchored target (+ 3 review fixes)

Commits `0ecec2c`, `a4475a9`, `a3bd276` on `methodology-rebuild`. Mechanism and rules are
in CLAUDE.md. Things a successor must not undo:
1. **AMC anchored == legacy, bit for bit** where the ticker has every session. That is the control.
2. **Never infer BMO/AMC from price** (audit rev-1 did; every number was circular).
3. **Never fabricate a timestamp; never auto-roll a non-session date.**
4. `resolved_events()` is the only gate into a corrected calibration.
5. Anchors are positions on the market-session grid, never the ticker's own rows.
6. One clock: naive NY wall time via `now_ny()`. The host runs UTC+3 (Israel); a
   host-clock stamp would freeze schedules into history permanently.
- Still open: 24 events on sessions where the ticker has no price row (mostly the
  2026-05-19..21 ingestion hole) — an ingestion bug, counted, never rolled.
- `get_next_earnings_dates()` (~line 560) labels `datetime.now()` as NY — same bug class,
  dead-ish legacy helper, left alone.

## 2026-09-05 — Phase 1: event frame, upcoming-score staleness fixed

- `groupby("stock").last()` skips NaN per column, so 100% of shipped upcoming calls were
  one earnings event stale (audit §Q4). Fix: `pipeline/events.py`, one row per event plus
  one pending row per stock; consumers read `is_pending == 1`.
- Rules: **never put a pending row in the daily frame**; a pending row reads the entropy
  `ffill` chain without updating it (letting it contribute moved 385 scores).
- Found along the way: `calendar_builder` was dead (rendered zero events every run);
  `save_predictions.py` had a live `NameError`.
- Open: **15 stale price feeds** (AVB, BK, CAG, CPB, CTRA, DAY, EA, EPAM, EQR, HOLX, LW,
  MOH, MTCH, PAYC, POOL) still carry a future earnings date with prices stopping as early
  as 2026-02-03. `scoring_slice.py` and `INCREMENTAL_CACHED_COLS` now redundant; clean up later.

## 2026-09-04 — First full end-to-end run; one work week per email

- `full_workflow.sh` ran end to end: pipeline → PDFs → parquets to droplet → digest →
  user confirmed the email arrived.
- **Product rule (user): every email covers exactly one whole Mon-Fri work week.** More
  must be explicitly asked for; weekend dates excluded. Monday run = this week, any other
  day = next week (running Tuesday means Wed-Fri are never emailed — keep Monday the habit).
  `--current-week`, `--weeks N`.
- `work_week_window()` is shared by the digest and the predictions snapshot — they drifted
  once (Friday run emailed ORCL/ADBE/COO/CPRT and recorded none). Do not re-inline it.
- **Backtest against the view `predictions_first_call`** (renamed from
  `predictions_week_open`), keyed on (stock, earnings_date).

## 2026-09-02 — Scope decision: weekly only

- **User: "weekly is enough."** No daily scoring on the droplet. The droplet only runs
  ingest + IV/EPS crons and serves Streamlit. The weekly local run produces everything
  and sends the digest. Do not resurrect droplet scoring without the user asking.
- Predictions stay local: stage5 writes git-tracked `db/predictions.duckdb`. One writer.
- `pipeline/incremental.py` has no caller and a latent `TypeError` (line 27). Deletable.
- Memory measurements: the full pipeline peaks at ~5.5 GB (frame 1.9 GB); float32 would
  save ~734 MB — `testing/calibration.py` is the gate. A droplet big enough to run the
  pipeline is an 8 GB box.
- EPS results were never backfilled: ingestion is INSERT-only and the skip rule hid last
  quarter's result. Fixed with an UPDATE pass + `EARNINGS_RESULT_BACKFILL_DAYS`.
- **Trap:** emulating `.last()` with an ffill manufactures signals (invented an "Extended
  Beat Streak" on ADSK). Leave flag columns NaN off earnings days. **Do not fill them.**
- **Repo conventions (user):** `pipeline/` holds only pipeline stages; stages read as named
  function calls; droplet and local must produce identical results.
- **The repo is PUBLIC** (`Savin97/breakwater`).

## 2026-09-01 / 08-31 — cron ingest-only, predictions table, High Conviction bug

- `cron/cron_ingest.py` is ingest-only (`stage1(incremental=True)`); 285 MB, fits the droplet.
- **stdout is block-buffered under cron and lost on SIGKILL** — only stderr lines in
  `/var/log/breakwater_ingest.log` show real progress.
- Merged (not rebased) on purpose: `config.py` cites `f3dd1e2` and predictions rows store
  `git_commit`; a rebase orphans both.
- Predictions: `analysis/save_predictions.py`, own DB `db/predictions.duckdb`
  (un-ignored — it is the only copy), upsert keyed (stock, earnings_date,
  prediction_asof_date). Archive starts 2026-08-31.
- `is_high_conviction` was silently False on ~98% of rows (NaN bucket off earnings days).
  **The suite passed before and after** — the fixture had zero High Alert rows. Lesson:
  check a new test fails against the bug before trusting a green suite. Other
  fixture-driven tests may be vacuous; not audited.
- MODEL_VERSION renumbered to 0.3.1 (old "1.0" = 0.1, "1.1" = 0.2; mapping in config.py).
- Droplet has **no backups**.

## 2026-08-29 — Lift promotion, logging, parallel yfinance fetches

- Lift promotion (`f3dd1e2`): Normal → Elevated at lift ≥ 1.5, → High Alert at ≥ 3.0.
  Measured [retracted] capture 43.6% → 56.8%; multiplying score by lift dropped top-decile
  lift 3.70x → 2.98x, so lift is a gate, not a multiplier. (The 2026-09-28 refit found
  promotion worse than flagging the same count by score.)
- Logging: `utilities/logging_utilities.setup_logging()`, stdout, `LOG_LEVEL` and
  `NOISY_LIBRARIES` in config.py (weasyprint needs ERROR). `main.py` deliberately untouched.
  Rule: logging = what the program is doing; print = the output you ran it to read.
- Report logo pointed at a file that never existed; every PDF had a broken image. Now
  `report/img/breakwater_logo.png`.
- Parallel fetches: network work in a thread pool, DB writes stay sequential (DuckDB
  connections aren't thread-safe). 11.7x faster. If SSL resets cluster, drop
  `YFINANCE_MAX_WORKERS` to 4-5.
- The note here that `main.py` runs `incremental=False` (the paid path) was already wrong:
  it has passed `incremental=True` (yfinance) since `117ee16`, 2026-08-15. Corrected 2026-09-29.
- User preference: constants go in config.py with clear names.

## 2026-08-02 → 08-28 — Droplet cron incidents (from infra notes)

Repo at `/var/www/breakwater`, deploy = push + `git pull` on the droplet. Website repo:
local `/home/Michael/projects/harbor_webpage`, server `/var/www/harbor_webpage`, GitHub
`Savin97/harbor_webpage`.
1. **Invoke cron scripts as modules**: `cd /var/www/breakwater && .venv/bin/python -m
   cron.<module>`. By file path, `cron/` lands on `sys.path` → `No module named 'config'`
   (IV stalled from 2026-06-26, EPS never ran).
2. **Never positional `SELECT *` inserts** against a table whose column order can drift
   (`snapshot_hour` ended up in a DATE column).
3. **DuckDB allows one writer** — never schedule two DB jobs on the same minute.
4. **Droplet TZ is UTC and Ubuntu's cron ignores `CRON_TZ`.** Times are written in UTC
   inside 14:30-20:00 UTC (market hours under both EDT and EST). Don't change the system
   timezone: `snapshot_hour` / `ingested_at` history is UTC.

```
45 14 * * 1-5   cd /var/www/breakwater && .venv/bin/python -m cron.cron_eps_estimates >> /var/log/breakwater/eps_estimates.log 2>&1
0  15 * * 1-5   ... -m cron.cron_iv >> /var/log/breakwater/iv.log 2>&1
30 16 * * 1-5   ... -m cron.cron_iv
0  18 * * 1-5   ... -m cron.cron_iv
30 19 * * 1-5   ... -m cron.cron_iv
0 6 * * *       ... -m cron.cron_ingest >> /var/log/breakwater_ingest.log 2>&1
```
Pre-fix crontab backup: `/root/crontab.backup.20260828`.
- Ticker lifecycle (2026-08-10/15): `stock_data.status` reconciled against Wikipedia each
  run; renames in `data/ticker_renames.csv` (BK → BNY, SATS → ECHO).
- **`full_workflow.sh` overwrites the local DB with the droplet's** — it silently wiped a
  local schema migration twice. Migrate the droplet DB, then sync down.
- Still open: `eps_estimates` gap Aug 6-7 never explained; stale untracked
  `data/breakwater.duckdb` + `next_earnings_df.csv` on the droplet.

## 2026-06-23 — Reddit/X comment playbook (from marketing notes)

- Comment with real data; never hype, never trash a name; no directional calls — the
  model flags tail risk, not direction. Soft plug: "I ran it through a risk model I use".
- Data to pull: tier, peer percentile, recent 3d reactions, beat rate, beat-but-fell
  rate, expected move (IV), `iv_vs_hist_ratio`, `pre_earnings_drift_flag`.
- Angles that landed: "beat but stock fell" (NKE 73% beat rate, fell after 45% of beats);
  options under/overpricing via `iv_vs_hist_ratio` (FDX 0.72, MU 1.63); "Compressed drift";
  "coiled spring" (calm quarters + Compressed + High Alert); macro-catalyst pushback with
  real price data; flag tail risk when someone is on margin.
- Examples written that day: MU, FDX, NKE. Not in universe: SOFI, ELF, CELH, RVLV.

## 2026-06-09 — Social media strategy (from marketing notes)

- X: primary, 3x/week (Mon/Tue weekly watch with chart, Wed/Thu outcomes, Fri optional).
  Reddit: comment in any thread on a stock reporting that week — r/stocks, wallstreetbets,
  investing, StockMarket, thetagang, options, SecurityAnalysis, Daytrading.
- **Content rules:** no model lift numbers, calibration stats or methodology; no mention
  of ML/models; not options or trading advice; yes to factual history (avg move,
  frequency); "I track earnings tail risk across the S&P 500" framing; always link
  harbor-markets.com, never the raw dashboard.
- Weekly: `python report/chart_weekly.py` → `output/weekly_chart.png`, pull stats, post,
  then comment on Reddit threads.
- Template: `★ $TICKER (High Alert) — avg ~X% move, Y of 8 quarters moved >5%. [context]`
  … `Full weekly tracker → harbor-markets.com`.

## 2026-06-07 — Codebase audit + incremental pipeline

- Removed per-function `df.copy()` from ~34 functions (stage entries are the copy
  boundary), fixed three positional `.to_numpy()` assignments, deleted dead code. ~120s → ~80s.
- User asked to keep: reaction_1d/5d, is_up/down, z-score columns, the p90 bucket chain,
  AlphaVantage ingestion functions.
- Incremental pipeline built (`INCREMENTAL_CACHED_COLS`); its "bit-for-bit identical" claim
  was never true for the flags. Nothing runs it now (see 2026-09-02).

## 2026-05-17 → 07-27 — Early sessions

- 2026-07-27: `yf.download(end=...)` is exclusive → `end = today + 1`. Still open then:
  `data/stock_list.csv` stale; yfinance dates wrong ~20% of the time, often +7 days.
- 2026-06-01: `testing/calibration.py` built. [Retracted] High Alert 40.2% vs 6.9% base,
  HC 52.4%. Product framing: sell "which 15-20 events matter this week"; don't chase false
  negatives in Normal. `cv_website` renamed `harbor_webpage`.
- 2026-05-31: digest and reports were reading past events for upcoming dates — fixed
  (the `.last()` approach later turned out one event stale; see Phase 1).
- 2026-05-30: IV (`expected_move_pct`, `atm_iv`) into reports; weekly digest built;
  stage5 auto-selects High Alert + Elevated. Layout frozen.
- 2026-05-27: window grid search chose rolling-28 for p75 ([retracted] 4.49x avg lift).
  The 2026-09-24 work found a plain expanding mean does better.
- 2026-05-19: AlphaVantage cancelled; yfinance is the active ingest path.
- 2026-05-18: HC (High Alert + drift flag) chosen over surprise-based variants
  ([retracted] 4.93x); memory moved into `.claude/memory/`.

## 2026-05-30 — Product direction and build list

- Target: retail/prosumer options traders (straddle/strangle buyers, hedgers) — not
  institutional quants. Sells move *magnitude*, not direction. Price $50-200/month.
- Live: harbor-markets.com (landing page), harbor-markets.com/breakwater (Streamlit).
- Revenue path: Stripe payment gate on the dashboard; the email digest as delivery.
  **Not built yet.**
- The original pitch ("4.5x lift, 15 years OOS", "lead the landing page with it") is
  **retracted** — P4.1 retires every published figure until Phase 3 is ported.
- Deferred: IV signal validation (`iv_vs_hist_ratio`, time-aware join) until IV history
  accumulates; weekly chart polish. Not for now: SHAP, sector models, API, portfolio views.
