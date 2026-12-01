# Role 7 – Evaluation and Benchmarking Report (Preliminary)

## Evaluation methodology
We prepared 10 synthetic benchmark cases covering Biology, Statistics, Computer Science, and Health Science. Eight cases contained information supported by the provided text, while two cases tested how the system handles missing information.

A deterministic template-based method was used as the baseline, using manually annotated facts and distractors. The baseline recorded execution time, MCQ format validity, and missing-information handling. The same test cases were selected for comparison with Google Gemini. The benchmark data consists of synthetic teaching examples rather than actual lecture PDFs.

Question quality will be evaluated using four criteria: grounding, correctness, clarity, and distractor quality. Each criterion is scored from 0 to 2, giving a maximum of 8 points.

Feedback quality will be evaluated using three criteria: grading accuracy, supporting evidence, and usefulness. Each criterion is scored from 0 to 2, giving a maximum of 6 points.

Automated validation checks the structure of generated questions, while factual correctness and feedback quality require human review. The final quality scores will be recorded after reviewing the live Gemini outputs.
## Results
- Test cases evaluated: 10 synthetic baseline cases (8 covered cases and 2 missing-information cases).
- Question-quality mean: N/A (human evaluation pending; 0 cases rated).
- Feedback-quality mean: N/A (human evaluation pending; 0 cases rated).
- MCQ format validity: 100% (8 out of 8 baseline MCQs passed structural validation).
- Missing-information refusal accuracy: 100% (2 out of 2 unsupported baseline cases were correctly marked as not covered).
- Mean baseline execution latency: 0.03023 ms across 10 synthetic cases (template generation only; not end-to-end quiz latency). Live Gemini latency: N/A (pending measurement).
- Provider/model and token costs: N/A for the template-based baseline (no API calls). Gemini token usage and estimated cost: N/A (pending live benchmark results).
- Manual quiz-preparation time: N/A (not measured yet).
- StudyMate preparation + checking time: N/A (not measured yet).
- Time saved: N/A (manual and StudyMate preparation times have not yet been measured).

## Limitations and observed failure
The baseline evaluation used only 10 synthetic test cases rather than real lecture PDFs. Its questions were generated from manually annotated facts and distractors, so the results do not demonstrate the quality of AI-generated questions. Human ratings, actual Gemini performance, and end-to-end application latency have not yet been measured. During local testing, the Gemini API returned a 403 PERMISSION_DENIED error because the Google Cloud project was not eligible for the free tier. Live benchmarking has therefore been requested from a teammate with a working API key. No model-quality failure has yet been confirmed from a live benchmark.
## Verification
Automated testing was performed on December 1, 2026, using Python 3.12 and the command `py -3.12 -m pytest -q`. All 796 tests passed in 24.11 seconds.

The baseline results file, dated November 17, 2026, contains 10 synthetic cases, including 8 structurally valid MCQs and 2 correctly identified missing-information cases.

A live Gemini API connection was attempted but returned HTTP 403 PERMISSION_DENIED because the project was not eligible for the free tier. Live benchmark results and human quality ratings are pending. No real lecture PDFs were evaluated in the reported baseline.
