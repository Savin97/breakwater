# Independent audit of 0.4.0 (30d6675) — data findings and remediation, 2026-10-14

The independent review found four high-severity defects (H1 prospective eligibility, H2
same-day overwrite, H3 dashboard freshness, H4 adjusted-price ingestion) and medium items
(report-day price gaps dropping events, previous-event IV, the research rebuild, publication
provenance). This file records what was **measured on the production data** before anything
was changed, and what changed. It reports no performance figure.

Data: local copy of the droplet DB pulled 2026-10-12 (prices to 2026-10-12, 503 stocks).
Reference: a fresh yfinance download (auto_adjust=True, the ingestion's own mode, with
split/dividend actions) of every stock on 2026-10-14. Diagnostic scripts and outputs are in
the gitignored `output/audit_2026-10-14/`. Nothing in the DB was rewritten.

## 1. How the stored prices were built

`prices.ingested_at` shows it directly: every stock's history up to 2026-02-11/13 came from
ONE Alpha Vantage adjusted-close full load (2026-02-12 or -14; checked: exactly one load per
stock), then yfinance appended dates after the DB's global max — daily, except one catch-up
batch on 2026-05-19 covering 2026-02-23..05-18.

## 2. H4 — adjustment-basis breaks (stored / fresh ratio steps)

| period | 1–5% steps | 5–20% | >20% | cause |
|---|---|---|---|---|
| after 2026-02-11 (yfinance appends) | 159 | 1 | 9 | **verified**: each large step is a corporate action after the earlier rows were ingested — APH 2:1, BKNG 25:1, CRWD 4:1, CTVA 6.665, CVNA 5:1, DD 1:3, FDX 1.241, KLAC 10:1, MNST 2:1, SPGI 1.057; the small ones are dividends (64 at the 2026-02-23 batch seam) |
| inside the Alpha Vantage loads | 3,186 + 1,156 one-day spikes | 223 + 99 | 26 + 5 | **provider disagreement**, not this mechanism; 2000–2015 almost entirely (2016: 23 steps, 2018–2025: 23) — unverified which source is right |

Outcome impact (all 25,999 available corrected 3-session outcomes, same anchor/endpoint):

- **Verified contamination: MNST 2026-08-06 (AMC)** stored −51.65%, available and extreme;
  coherent prices give −3.29%. Six more 2026 outcomes differ by 0.5–1.2% (dividend seams).
- Effect of fixing the verified cases on Model B: 17 raw signals change (7 stocks, max
  0.0085); **one pending tier changes: MNST Elevated → Normal**; 2026 completed scored events
  (n 1,450) AUC 0.7166 → 0.7161; the 2014–2025 reference sample is untouched.
- Treating yfinance as correct everywhere (upper bound for the provider disagreement):
  16 raw signals change by > 0.005; reference p80/p90 0.05557/0.06960 → 0.05558/0.06957;
  label flips at 8%: MET 2017-08-02 (Brighthouse spin-off; stored +10.8% looks wrong, fresh
  −1.1%) and DOW 2026-07-23 (−8.00% both ways, rounding). Not material; not changed.
- 9 inactive/renamed tickers (AVB, BK, CTRA, DAY, EA, EQR, HOLX, PSKY, WBD) have no fresh
  history and are unverifiable; their only large 2026 move is PSKY +20.8% on 2026-02-27.

**The frozen 2014–2025 reference cannot contain H4 contamination** (each stock's pre-2026
history is one consistent load); the 2026 evaluation contains MNST.

## 3. Market-wide hole 2026-05-19..21

Only AAPL, NVDA and TSLA have prices on those three sessions (rows written 2026-05-25
12:22, which moved the global max to 05-21; every later run started at 05-22). 497 of 500
live stocks miss all three. The session grid itself is complete (6,734 sessions = the
exchange history 2000-01-03..2026-10-12, none extra). Cost: 19 computable 2026 outcomes
(18 events vanished from the frame, 1 `unavailable_endpoint_price_gap`). Elsewhere only 28
single-stock missing sessions (13 in 2006).

## 4. Catalog events missing from the event frame (pre-fix)

| catalog event (after stage-2 dedup) | count | kind |
|---|---|---|
| in frame (completed / pending) | 45,725 / 482 | — |
| before the stock's price history | 967 | intentional |
| after the stock's last price (future beyond the pending one, delisted) | 22 | intentional |
| report date not a market session (weekend/holiday) | 297 (53 timestamped) | **silently dropped** |
| market session, ticker has no price row | 20 (18 = the May hole, 2006, 2008) | **silently dropped** |

None of the 317 dropped events had a computable corrected outcome on the current prices.

## 5. What changed

- Event identities from the catalog; the 317 events are back as completed rows with explicit
  statuses (297 `unresolved_no_session`, 20 `unresolved_price_gap`). **Every Model B value of
  the 46,207 existing events is unchanged; available outcomes stay 25,999.**
- IV context only beside its own event: hidden on **40 of 482 pending calls** whose snapshot
  predates the stock's previous report (e.g. NWSA 2026-11-05 beside a 2026-06-26 snapshot).
- Ingestion reconciles a window per stock (section 2 mechanism and the May hole cannot
  recur). Dry run of the one-time repair `since="2026-02-11"` in memory: 495 stocks, 408
  basis changes, 1,883 rows filled (May 19–21 → 494 stocks); pre-2026-02-11 returns change
  by ≤ 9e-16 and 0 of 24,812 outcomes ending before then change; all 1,187 later outcomes
  then match the fresh history (32 were off by > 0.1%); MNST → −3.29%. **Not run on any DB.**
- Publication generations, append-only archive with publication time and revisions,
  announcement-time eligibility, generation-keyed dashboard (CLAUDE.md, *Scoring ≠
  publishing ≠ archival*). Archive migrated: 63 legacy rows identical, all void, no
  publication time (never eligible).

## 6. Repair validated on a disposable copy (2026-10-15)

Two copies of the production DB (`763649d4…`, prices to 2026-10-12) under the gitignored
`output/audit_2026-10-15/repair/`: one untouched (baseline), one repaired with
`incremental_ingest_all_prices_yf(con, since="2026-02-11", today="2026-10-12")`, which
fetched live yfinance data for the 482 active priced stocks. Stages 2–4 of the current code
ran on each (cwd = the copy; the live DB hash was checked unchanged before and after).

| check | result |
|---|---|
| failures / basis changes | 0 / 399 stocks, each logged once in `price_basis_log` |
| MNST | rows to 2026-08-07 × 0.5 (94.16 → 47.08); 2026-08-06 reaction −51.65% → **−3.29%** |
| 2026-05-19..21 | 3 → 482 stocks per session; rows 2,926,454 → 2,927,893 |
| before 2026-02-11 | same 2,844,472 rows; one factor per stock = the logged factor (spread ≤ 4e-16); daily returns change ≤ 9e-16; 104 stocks untouched |
| rerun (×3) | no rescale, no duplicate (stock, date), row count unchanged; window rows differ by ≤ 3.4e-7 relative (yfinance float noise, below the 1e-6 tolerance) |
| outcomes | 19 newly available (the May hole: 17 `unresolved_price_gap`, 2 endpoint gaps; 7 of them ≥ 8%), 0 lost, 897 2026 values move, 30 by > 0.1%; label flips: MNST, DOW (−8.00% both ways) |
| Model B | raw signal moves > 1e-12 on 1,034 events (all 2026+), > 0.001 on 8; pending tiers: **MNST Elevated (86.9) → Normal (80.0)** only; pre-2026 signals differ ≤ 2.2e-16 — which flips one retro tier sitting exactly on the boundary (TRGP 2022-11-03, percentile 80.0, Elevated → Normal; internal history only) |
| live 2014–2025 reference sample | identical identities (n 20,493); signals ≤ 1e-16, quantile grid ≤ 7e-17; `scoring/model_b_reference.json` and the pinned snapshot untouched (hashes, `--check` MATCHES) |

Live 2026 scored events with a corrected outcome (retro-scored, internal):

| | n | base rate | ROC-AUC | PR-AUC | top-10% capture | top-20% capture | High Alert hit |
|---|---|---|---|---|---|---|---|
| before repair | 1,450 | 0.2462 | 0.7166 | 0.4258 | 0.2017 | 0.3838 | 0.5167 |
| after repair | 1,469 | 0.2478 | 0.7158 | 0.4278 | 0.2005 | 0.3874 | 0.5220 |

2014–2025 is identical to four decimals (n 20,493, AUC 0.7230). The frozen validation on
the snapshot (2026 n 1,436, AUC 0.7174) does not change: it reads the pinned inputs.

Against the 2026-10-14 dry run: the same MNST fix and 19 added outcomes; 30 rather than 32
corrections > 0.1% — the two not repaired are **POOL 2026-02-19** (−15.56% stored vs −14.42%;
extreme either way) and **TAP 2026-02-18** (−3.65% vs −2.66%), inactive stocks the
active-only ingestion does not fetch. Not material; listed as open.

## 7. Open, for the maintainer

1. Run the price repair on the droplet DB (backup first), then re-run the pipeline: expected
   changes as in §6 — MNST's outcome and tier, 30 small 2026 outcome corrections, 19 added
   2026 outcomes. The frozen reference and the pinned snapshot do not change. Decide whether
   to also reconcile the inactive POOL and TAP (the function takes only active stocks).
2. Deploy dashboard code and the first generation together (the workflow refuses unless the
   droplet runs the same commit) and restart the dashboard process after pulling; remove or
   disable old landing-page track-record files.

## 8. Repair revalidated with the completed-session rule (2026-12-03)

The intraday-close defect (Monday runs during market hours stored the latest trade as the
close: 2026-10-26, 11-16, 11-23) is now prevented at ingestion: requests end at the last NYSE
session whose scheduled close + 2 h has passed, and provider rows are validated before they
are written or used for the basis factor (CLAUDE.md, *Only completed sessions are stored*).

The `since="2026-02-11"` repair was rerun with that code on disposable copies of the local DB
(`460ec972…`, prices to 2026-11-27 — the same file as the 2026-11-29 reassessment). Live
yfinance fetch on 2026-12-03 at 14:15 ET (market open; stored through 2026-12-02, nothing
for 12-03), plus an offline replay of the same downloads capped at 2026-11-27 so that the
comparison with the unrepaired copy isolates the repair. Artifacts in the gitignored
`output/fixes_2026_12_03/repair/`.

| check | result (capped copy unless stated) |
|---|---|
| reconciled / basis changes | 480 active stocks / 398 (16 > 5%: DD, BKNG ×0.0397, KLAC, SNDK, CVNA ×0.2, CRWD, APH, MNST ×0.5, FDX, …) |
| not repaired | 22 inactive tickers (not fetched) + **AES** (active; yfinance returns no data for it on 2026-12-03, "possibly delisted") |
| 2026-05-19..21 | 3 → 480 stocks per session; rows +1,433 |
| before 2026-02-11 | 2,844,472 rows; one factor per stock (spread ≤ 4.4e-16); daily returns change ≤ 8.9e-16 |
| window rows vs provider | identical; no duplicate (stock, date) |
| mid-session closes | stocks whose daily return is off the provider's by > 0.5%: 164 / 142 / 116 on 10-26 / 11-16 / 11-23 (and 168 / 138 / 114 the next day) → 0 |
| idempotence | replay: 0 rows changed; live rerun: 0 basis changes, row count unchanged, max relative change 3.6e-7 (download noise, below the 1e-6 tolerance) |
| outcomes | 19 newly available (7 ≥ 8%), 0 lost; 1,168 change (all 2026), 97 by > 0.1 pp, 19 by > 1 pp; pre-2026 ≤ 2.2e-16 |
| known artifacts | BKNG 2026-02-18 −96.4% → −9.3%; CVNA 2026-02-18 −82.0% → −10.1%; MNST 2026-08-06 −51.6% → −3.3% |
| ≥ 8% label flips | MNST (→ no), ADI 11-24, BX 10-22, META 10-21 (→ yes); DOW 2026-07-23 is exactly −8.00% and lands either side between two downloads |
| tiers | BKNG 2026-04-28, 08-04, 11-03 and pending 2027-02-24 High Alert → Elevated (92.2 → 84.1 pending); MNST 2026-11-05 and pending 2027-02-25 Elevated → Normal (86.8 → 79.9); no other change |
| live 2014–2025 reference sample | same 20,538 identities, signals ≤ 1.1e-16; `model_b_reference.json`, pinned snapshot untouched, `--check` MATCHES |
| vs the 2026-11-29 repaired copy | 0 outcomes differ by > 0.1 pp (max 2.8e-7), 0 tier differences; 3 rows / 1 basis change fewer (AES) |

**Order matters.** The factor is taken on the first date the stored history and the
download share. A routine run (no `since=`) on a DB that still holds mid-session closes,
whose window happens to start on one (simulated: window from 2026-10-26), takes the factor
from the contaminated row and makes the Oct 23 → Oct 26 return permanently wrong: 164
stocks off by > 0.5%, up to 4.0% (DASH). The repair first, then the same routine run: 0.
So the one-time repair must precede the first reconciling run on the production DB.

## 9. Basis factor from evidence, not one row; repair from 2026-02-09 (2026-12-03, later)

**The defect.** `reconcile_stock_prices` rescaled every stored row before the fetched window
by fresh/stored on the earliest common date. One wrong stored row there is multiplied into
the whole older history. Reproduced on a disposable copy of the 2026-11-29 DB with the
2026-12-03 code (routine run at 2026-12-10 19:00 NY, 45-day window from the mid-session
Monday 2026-10-26, offline replay of one live download taken 2026-12-03):

| run on the unrepaired copy | Monday rows still off Yahoo > 0.05% | Oct 23→26 return off > 0.5% | max error | recorded / blocked |
|---|---|---|---|---|
| 2026-12-03 code | 0 (error moved into history) | 164 | 4.0% (DASH) | nothing; stage 2 builds on it |
| new code | 447 (unchanged) | 164 (unchanged) | — | `PriceRepairRequired`, nothing fetched or written |
| new code, repair marker inserted by hand | 429 | 164 | — | 438 stocks refused and left unchanged, 42 accepted (all within 0.05%); stage 2 refuses |
| repair (since 2026-02-09) first, then the routine run | 0 | 0 | 0 | nothing open |

**The rule.** The first 3 common sessions must agree on the factor within 5e-4. Measured
spreads of the first three ratios over all 480 active stocks:

| window start | > 1e-5 | > 1e-4 | max | what the three sessions are |
|---|---|---|---|---|
| 2026-10-20, 2026-10-27 | 0 | 0 | 1.0e-7 | yfinance rows, one basis (download noise) |
| 2026-10-26 | 478 | 475 | 4.3e-2 | the mid-session Monday + two good rows |
| 2026-02-09 | 8 | 3 | 2.2e-4 | Alpha Vantage rows (AV vs Yahoo dividend adjustment) |
| 2026-02-11 | 26 | 17 | 1.1e-2 | 1 AV row + 2 old yfinance appends on another basis |

Hence the repair now starts on **2026-02-09**: with Feb 11 the second and third evidence
rows sit on the other side of the AV/yfinance seam the repair exists to remove.

**Repair revalidated from Feb 9** (`output/fixes_2026_12_03b/repair/`; same download,
replayed with today=2026-11-27 and 2026-12-02): 480 reconciled, 0 refused, 397 basis
changes, AES (no Yahoo data) not reconciled; rows 2,943,774 / 2,945,214 — identical to
§8; no duplicates; May 19–21 480/480/480; pre-Feb-9 rows one factor per stock (spread
4.4e-16); rerun: 0 basis changes, 0 rows changed; the ordinary run afterwards is allowed
and changes nothing; `verify_repaired_db.py`: all hard checks pass. Against the §8 repair
(Feb 11), same horizon: 0 outcomes differ by > 1e-9 except 332 by ≤ 2.6e-7 (download
noise), 0 label flips, 0 tier changes; daily returns differ on 9 rows (Feb 10/11 of the 8
stocks above), max 2.3e-4. Against the unrepaired baseline the changes are §8's: 19
outcomes become measurable, ADI/BX/META → ≥ 8%, MNST → < 8%, BKNG High Alert → Elevated,
MNST Elevated → Normal (pending calls included). BKNG/CVNA 2026-02-18 −96.4%/−82.0% →
−9.3%/−10.1%, MNST 2026-08-06 −51.6% → −3.3%.

*Correction to §8:* "permanently" holds for routine runs, whose windows never reach back to
the seam again. A later `since=` repair recomputes the factor from earlier rows and would
undo it — but with the old rule nothing recorded the error, so nothing would have prompted
one. The new rule refuses and records it instead.

## 10. Repair recorded per stock; archive verified field by field (2026-12-06)

**Partial repair.** The repair run wrote one database-wide `price_repairs` row even when a
stock was not reconciled (AES: Yahoo returned nothing in the 2026-12-03 download), and
ordinary ingestion only asked whether that row existed. Reproduced with the 2705f77 code on
a synthetic legacy DB (`output/fixes_2026_12_06/repro/`): repair run with AES unavailable →
marker `(1 reconciled, not reconciled: AES)`; AES served again → the ordinary run fetched it
from 2026-11-02 (the routine 45-day window), so its mid-session 2026-10-26 row stayed 1.7%
off (87.16 vs 85.70) and its calls were scored from the unrepaired history.

Now `price_repaired_stocks` records, per stock and in the same transaction as its prices,
that a reconciliation whose window started on or before 2026-02-09 (or a full first load)
succeeded. A stock with rows dated on or before 2026-02-11 and no record still needs the
repair (`stocks_requiring_repair`): every ingestion run, ordinary or targeted, gives it the
repair window again (through the same evidence rule — a refusal is an open integrity issue,
stage 2 stops), and until it succeeds the production event frame withholds its outcomes
(status `unavailable_price_unrepaired`): all of them for an active stock, so its upcoming call
is **Unscored** by Model B's own rule (not dropped, not Normal); for an inactive stock only the
horizons that touch a session after 2026-02-11 (Alpha Vantage-only outcomes are unaffected
by the legacy damage). The database-wide row now means only "the full repair run happened";
it still gates ordinary ingestion on the legacy DB so the first repair goes through the
backup-and-verify procedure.

**Revalidated** (`output/fixes_2026_12_06/repair/`, same offline download as §9, today
2026-11-27): 480 reconciled, 397 basis changes, 0 refused; 480 per-stock records; still
requiring the repair: AES (active) and the 22 inactive stocks; rerun 0 basis changes, 0 rows
changed; a routine run afterwards changed no stored row and gave only AES the repair
window. Event frame against §9's: for the 480 repaired stocks **0 differences** (outcomes,
statuses, raw signal, priors, score, tier, cutoff — BKNG → Elevated and MNST → Normal stand).
Differences only on the 23 unrepaired stocks: 104 outcomes withheld; **AES's call
(2027-03-01) Normal → Unscored** (59 → 0 usable priors); 55 retro-scored history rows of
EPAM and KVUE change tier (internal only; past events never show a score). On the unrepaired
legacy DB itself (`ingest=False`) every call is Unscored; ordinary ingestion refuses that DB
anyway.

**Archive verification.** `unrecorded_calls` accepted any row for the event with
`generation_id = ?` OR `call_sha256 = ?`. Reproduced on 2705f77: a row of the generation with
its tier and score rewritten still counted (check-live exit 0); `artifact_sha256` and
`published_at` were never compared; an archive retry over a corrupted row exited 0 ("retried");
an identical call from a LATER generation made a never-archived earlier one count as
recorded. Now (`archive_state`) a call is recorded only by this generation's own row with its
call re-hashed from the stored fields (`CALL_FIELDS`/`call_sha256`), the stored hash, the
artifact and the receipt's `published_at` all matching — or by an identical call published
strictly EARLIER with published_at, generation and artifact (not voided). A row that exists
but differs is a mismatch: the writer refuses (exit 3, nothing written, nothing
overwritten, archived.json not written) and check-live refuses to replace the generation.
A generation archived out of order gets its own revision number (max + 1).
