# Final comparative benchmark (Role 7)

Template vs direct full-context LLM vs StudyMate retrieval-grounded generation, on the two original lectures
(main `18f72c3`, Gemini `gemini-3.5-flash-lite`, 60 recorded runs on 2026-12-04).

* **Results, plus report, slide and demo text:** [`RESULTS.md`](RESULTS.md)
* **Methodology and limitations:** [`METHODOLOGY.md`](METHODOLOGY.md)
* **Independent offline re-verification of every figure:** [`results/verification_report.md`](results/verification_report.md) (all checks passed)

**Status:** the automated measurements are final. **The question-quality scores are human-reviewed** (one independent
human reviewer, blinded, 49 items; `results/human_review_results.md`). The earlier AI-assisted scores are kept for comparison.

This folder is self-contained. It does **not** modify application code or the existing files in `evaluation/`. The earlier
synthetic direct-prompt benchmark (`evaluation/run_benchmarks.py`, 10 hand-written snippets) is a different experiment and is
**not** a full-context lecture benchmark.

## Contents

| Path | What it is |
|---|---|
| `run_final_benchmark.py` | Runs the three methods on both lectures. Appends one JSON line per run to `results/raw_<UTC>.jsonl` and writes `results/meta_<UTC>.json` (commit, model, settings, PDF SHA-256, plan). **Makes paid API calls.** |
| `template_generator.py` | Benchmark-only, offline, deterministic cloze generator (method 1). |
| `analyze.py` | Offline. Builds `results/tables_*.md` and `results/summary_*.json` from the raw files (all batches combined by default). |
| `verify_results.py` | Offline. Independently re-derives every metric from the raw data, re-runs the per-question checks against a fresh extraction, classifies provider vs application failures, and checks every figure in `RESULTS.md`. Writes `results/verification_report.md`. |
| `build_human_review.py` | Offline. Builds the blinded human-review package in `review/human_review/`. (Do not re-run: it would reshuffle the IDs that the completed sheet refers to.) |
| `analyze_human_review.py` | Offline. Validates the completed human sheet, unblinds it with `review/human_review_key.json`, and compares it with the AI-assisted scores. Writes `results/human_review_results.md` and `results/human_review_summary.json`. |
| `results/raw_20261204T133847Z.jsonl`, `results/raw_20261204T135008Z.jsonl` | **Raw data for all 60 runs**: every failed run, every HTTP attempt (latency, tokens, errors) and every generated question with its automated checks. Nothing has been removed. |
| `results/meta_*.json` | Run configuration per batch. |
| `results/tables_20261204T133847Z+20261204T135008Z.md` | Final combined tables (the per-batch tables are also included). |
| `review/human_review/` | The blinded worksheet, blank score sheet and lecture pages sent to the human reviewer. |
| `review/human_review/completed/human_review_scores_SA.csv` | **The reviewer's completed sheet, unmodified** (49 items, scores and justifications). |
| `review/human_review_key.json` | Method key for the human worksheet (H01–H49 → method, run, question, AI-review ID). |
| `review/blinded_review.md`, `review/review_key.json`, `review/quality_scores.json` | The earlier AI-assisted review: sheet, method key, and scores with justifications (superseded, kept for comparison). |
| `results/human_review_results.md`, `results/human_review_summary.json` | Validated, unblinded human scores and the human vs AI comparison. |

## Human review

The blinded package (`HUMAN_REVIEW_WORKSHEET.md`, `human_review_scores.csv`, `LECTURE_PAGES.md`, plus the two lecture PDFs)
was sent to the reviewer while the method keys and AI scores were withheld from the repository. The completed sheet was
returned on 2026-12-05 and is stored unmodified; the keys and AI scores were then added so the unblinding can be checked.

## Reproduce

Run from the repository root on Windows, with the project's `.venv`:

```powershell
# Offline (no API calls): re-check the recorded results and rebuild the tables
.venv\Scripts\python -X utf8 -m evaluation.final_benchmark.verify_results
.venv\Scripts\python -X utf8 -m evaluation.final_benchmark.analyze
.venv\Scripts\python -X utf8 -m evaluation.final_benchmark.analyze_human_review

# PAID: a new batch (needs a configured .env with a Gemini key). One batch is about 34 HTTP requests,
# roughly $0.04-0.05 at the 2026-12 price. The 30 s pause avoids per-minute rate limits.
.venv\Scripts\python -X utf8 -m evaluation.final_benchmark.run_final_benchmark --runs 5 --pause 30
```

The lecture PDFs are read from `%USERPROFILE%\Downloads\` under their original file names (`LECTURES` in
`run_final_benchmark.py`). Their SHA-256 hashes are stored in `meta_*.json`, and `verify_results.py` checks them. Note that
`verify_results.py` checks the published figures of *these two batches*: after adding a new batch, update `RESULTS.md` and the
expected values in the script.

## Expected variation

LLM outputs, latency and provider availability vary between runs. On 2026-12-04, Gemini returned HTTP 503 on 39 of 68 requests.
Those runs are recorded as provider failures, separate from application validation failures (see `RESULTS.md`, section 2).
