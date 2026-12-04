# Role 7 – Evaluation and Benchmarking Report (Updated Preliminary Results)

**Project:** StudyMate AI (Personalized AI Tutor)  
**Evaluation status:** 7 synthetic MCQs and 6 grader-feedback examples scored by SA with AI assistance on December 2, 2026. A preliminary one-trial manual-vs-AI timing comparison has been completed; full independent PDF-grounding verification remains pending. The original integrated results below are historical results from commit `3b7a23a`. A teammate later reported a successful post-fix Ethics adaptive retest on `18f72c3` (PR #18).  
**Integrated code tested:** `main`, commit `3b7a23afd9efeffd69c507e63f11be8777782455`.  
**Live runs:** 2026-12-01 23:41–23:49 UTC (2026-12-02 Istanbul local time).  
**Model:** `gemini-3.5-flash-lite`; Python 3.12.10, Google GenAI 3.3.0 on the teammate's machine.

## Evaluation methodology

The evaluation uses **four distinct evidence types**, which must not be combined as though they were equivalent:

1. **Synthetic template baseline:** 10 hand-authored teaching cases in `evaluation/benchmark_cases.json`, of which eight are covered and two have missing information. The template receives manually annotated correct facts and distractors and makes no LLM calls. Consequently its very low latency does **not** measure autonomous quiz preparation.
2. **Live backend Gemini benchmark:** exactly the same 10 synthetic cases, passed through Role 1's LLM backend with direct MCQ prompts (`python -m evaluation.run_benchmarks --mode live`). This is **not** the integrated Role 3 quiz-generation pipeline. The live requests explicitly used temperature 0; the overall configured default is 0.2.
3. **Live feedback reference evaluation:** six synthetic correct/incorrect answer cases in `evaluation/feedback_cases.json`, through the real Role 4 grading and separate feedback-generation components. The prepared reference fact in each case was provided as its synthetic lecture chunk. Reference score accuracy and answer grounding were checked against those facts.
4. **Live integrated-app exercise:** two real text-based lecture PDFs, Ethics (20 pages) and Project Management (19 pages), through `app.py` via Streamlit `AppTest`. Tested PDF upload, summary, five-question quizzes, scripted correct/incorrect student answers, grading, explanations, progress and a next adaptive quiz, with up to two UI-level retries when a quiz was rejected.

Question-quality criteria are grounding, correctness, clarity and distractors (0–2 each; maximum **8**). Feedback-quality criteria are grading, evidence and usefulness (0–2 each; maximum **6**). The automated tests and format validator only verify behavior or structure; human-rated quality is not implied by passing them. The 15 accepted integrated questions were described as factually checked by the teammate, but full independently verified rubric scores were **not** supplied. The review worksheet now includes AI-assisted scores by SA for 7 synthetic MCQs and 6 grader-feedback examples. The integrated real-PDF questions have not been independently scored.

## Results

| Metric | Baseline (synthetic template) | Gemini live backend (synthetic) |
|---|---:|---:|
| Total cases | 10 | 10 |
| Covered cases yielding valid MCQs | **8/8 (100%)** | **7/8 (87.5%)** |
| Missing-information refusal correctness | **2/2 (100%)** | **2/2 (100%)** |
| Incorrect refusal on covered material | 0/8 | **1/8 (`cs_02`)** |
| Mean per-case execution latency | **0.09495 ms** | **625.78 ms** |
| Median per-case latency | 0.00665 ms | 588.20 ms |
| Input / output tokens | N/A (no LLM) | **1,449 / 618** |
| Estimated cost for entire benchmark | N/A (no LLM) | **$0.001980** |
| Question quality (/8) | N/A (not human-rated) | **7.29/8 (91.07%)** — 7 synthetic MCQs reviewed by SA with AI assistance |

**Interpreting the runner's 70% format-validity output:** its aggregate divides seven valid MCQs by **all 10** cases, counting even the two appropriate missing-information refusals in the denominator. The meaningful MCQ-format rate on *covered* material is **7/8 = 87.5%**. This is a structural metric, not independent question-quality scoring. On `med_02`, the model answered *Filter blood*, which is correct but narrower than the reference *Filter blood and remove waste*. The baseline is a manually supplied template and is not an equal-effort speed competitor to the LLM.

**Live Role 4 grading and feedback:** Six synthetic reference cases, **6/6 (100%)** grading scores matched the gold scores. Twelve model calls were attempted, including **one separate feedback-generation error** (`feedback_06`, `LLMNotInMaterialError`); the grading component's original feedback for that case remained correct. Across the recorded calls, mean latency **681.6 ms**, reported input/output usage **7,300 / 796** tokens, and estimated cost **$0.00418**. Note that usage is not available for the failed separate feedback request; the price estimate may exclude unreported usage.

**Human feedback-quality mean: 6/6 (100%)**, based on 6 synthetic grader-feedback examples reviewed by SA with AI assistance. The separate feedback-generation failure in feedback_06 is reported independently.

**Integrated app with real lecture PDFs:**

| Step | Ethics (20 pages) | Project Management (19 pages) |
|---|---|---|
| Upload and sourced summary | PASS | PASS |
| First mixed quiz (3 MCQ + 2 short) | PASS | PASS |
| Grading, feedback, progress | PASS (60%, 5/5 explanations) | PASS (60%, 5/5 explanations) |
| Adaptive quiz generation | **Historical FAIL** after 3 validation rejections on `3b7a23a`; later fixed in PR #18 | PASS on 3rd attempt (2 rejected attempts) on `3b7a23a` |
| Adaptive grading, feedback, progress | Not reached | PASS (60%, 5/5 explanations) |
| API calls recorded | 7 | 9 |
| Mean provider-call latency | 1924.1 ms | 1898.5 ms |
| Input / output tokens | 10,944 / 4,670 | 18,729 / 5,825 |
| Estimated cost | $0.01496 | $0.02018 |

A total of **15 accepted questions** were displayed and graded across the three completed quizzes. The teammate reports their answers, citation evidence and scripted grades were consistent, but the ZIP contains **truncated citation excerpts rather than both original PDFs**; independent end-to-end source verification therefore remains incomplete. The reported 60% quiz scores were produced with **scripted answers**, not real learners.

**Cost basis and totals:** Google Gemini 3.5 Flash-Lite Standard paid-tier prices on 2026-12-02 were **$0.30 per million input tokens** and **$2.50 per million output tokens (including thinking tokens)**. Reference: <https://ai.google.dev/gemini-api/docs/pricing>. The live direct benchmark cost $0.001980, reference grading/feedback cost $0.00418, and two integrated runs cost $0.035139. **Total estimated cost ≈ $0.04130 USD**, excluding an additional diagnostic call and any unreported usage for failed calls, taxes, discounts or billing differences. These figures are estimates, **not actual billed charges**.

**Human-led quiz-preparation time (preliminary, not fully unaided):** Approximately 706 seconds (11 minutes 46 seconds) for 3 MCQs and 2 short-answer questions. SA measured the time approximately; the first question was prepared during practice, and ChatGPT provided procedural guidance. This is not a controlled, fully unaided manual baseline.  
**StudyMate preparation plus checking time:** 178.95 seconds (2 minutes 58.95 seconds), including PDF processing (0.31 seconds), AI generation (6.17 seconds), and human review by SA (172.47 seconds). 
**Estimated time saved:** Approximately 527.05 seconds (8 minutes 47.05 seconds), representing a preliminary 74.65% reduction. This combines the teammate's server-side PDF and generation timing with SA's separately recorded review timing and compares it with an approximate, partly AI-assisted human-led preparation trial. It is not a controlled head-to-head or validated end-to-end speed comparison. 
**Mean end-to-end app quiz-preparation time:** N/A (no directly comparable end-to-end stopwatch measurement). The primary AI run recorded 0.31 seconds for PDF processing and 6.17 seconds for server-side quiz generation, excluding browser rendering and human review.

## Limitations and observed failures

- **`cs_02`: false refusal.** The provided synthetic lecture explicitly states that a primary key uniquely identifies each row, but Gemini returned `not_in_material`. One supported item therefore produced no MCQ.
- **`feedback_06`: separate feedback failure.** Reference-score grading was correct, but a subsequent standalone feedback request raised `LLMNotInMaterialError` despite relevant evidence.
- **Ethics adaptive quiz: historical failure, subsequently resolved.** On the historical `3b7a23a` run, three adaptive-quiz attempts were rejected; fragmented topic labels and incomplete source passages were suspected contributors. PR #18 (`18f72c3`) subsequently addressed the issue. The PR reviewer reports that 12/12 naturally planned adaptive quizzes validated in a later live Gemini retest on the original Ethics PDF. Those post-fix runs were reported by a teammate, not independently repeated as part of Role 7's original benchmark.
- **Project Management adaptive quiz:** Two responses failed evidence validation (`answer_evidence_not_cited`) before a third attempt succeeded. Retries need explicit reporting rather than counting only eventual success.
- **Generalizability:** Only 10 synthetic benchmark inputs, six reference answer cases and two real PDFs were tested. Each trial involved a limited number of calls. Results can vary with model changes, prompts, hardware, lecture content and retries.
- **Validation limits:** The historical 796-test automated suite used mocks/fakes for LLM calls, so the pass count cannot show live model reliability. Both real-PDF sources were not bundled in the received ZIP; some cited passages were truncated to 600 characters. The reported fact check is the teammate's, and no complete independent PDF verification has been performed here.
- **Remaining evaluation limitations:** Seven synthetic MCQs and six grader-feedback examples were scored by SA with AI assistance. These are limited single-run results with one reviewer and a small dataset; an independent live benchmark run shortly before the documented run produced a different format-valid count (8/10 versus 7/10). A preliminary one-trial timing comparison is complete, but controlled repeated trials, independent checks against the complete lecture PDFs, and Role 7's own full-app post-fix retest remain pending. A teammate separately reported success on the post-fix Ethics adaptive quiz.

## Verification and reproducibility

- **Integrated code tested:** main commit `3b7a23afd9efeffd69c507e63f11be8777782455`; run 2026-12-01 23:41–23:49 UTC.
- **Automated tests:** Historical integrated baseline (`3b7a23a`): **796 passed in 15.26 s** (teammate, Python 3.12.10); an earlier local run also reported **796 passed in 24.11 s**. The PR reviewer reports **834 passing tests on updated main `18f72c3`**. Automated test counts are not a measurement of live LLM accuracy.
- **Baseline:** `python -m evaluation.run_benchmarks --mode baseline --output Sarah_Evaluation_Results/baseline_results.json`.
- **Live benchmark:** `python -m evaluation.run_benchmarks --mode live --input-price 0.30 --output-price 2.50 --output Sarah_Evaluation_Results/live_results.json`.
- **Configuration:** provider Gemini; reported model `gemini-3.5-flash-lite`; temperature 0.2 by default; max output tokens 1024; max retries 1; validation retries 1; `.env` and API keys excluded from archived results.
- **Archived evidence:** `baseline_results.json`, `live_results.json`, `feedback_results.json`, `integrated_app_results.json`, `automated_test_results.txt`, `model_configuration.json`, `evaluation_summary.md` (seven-file ZIP supplied separately by teammate; the full archive is not committed to this PR). The numerical results are snapshots from individual live runs rather than averages from repeated benchmark trials.
- **Not yet independently verified by Role 7:** A repeat of the full integrated workflow on updated `main`, complete source-grounding checks against both original PDFs, and repeated controlled timing trials. The Ethics post-fix success was reported separately by the PR reviewer. The synthetic quality scores were reviewed by SA with AI assistance and do not represent independent validation of the full application.
