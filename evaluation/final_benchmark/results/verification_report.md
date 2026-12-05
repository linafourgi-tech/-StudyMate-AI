# Verification report (offline, no API calls)

## 1. Run bookkeeping

- PASS: 2 raw batch files found (['raw_20261204T133847Z.jsonl', 'raw_20261204T135008Z.jsonl'])
- PASS: 60 recorded runs (found 60)
- PASS: every (batch, method, lecture) has exactly 5 runs
- PASS: no duplicate (batch, method, lecture, run) records
- PASS: both batches ran on commit 18f72c3
- PASS: both batches used gemini-3.5-flash-lite at temperature 0.2
- PASS: ethics: lecture PDF SHA-256 unchanged (023e8cc21e0f…)
- PASS: pm: lecture PDF SHA-256 unchanged (13a24cba02bd…)
- PASS: attempt logs match recorded attempt counts and token totals for all 40 LLM runs
- PASS: every OK/PARTIAL run has questions; every FAILED run has none

## 2. Failure classification (provider vs application)

| Method | OK | Provider failure (HTTP 503/429 after retry) | Application validation failure | Invalid model output | Template shortfall | Other |
|---|---:|---:|---:|---:|---:|---:|
| template | 10 | 0 | 0 | 0 | 10 | 0 |
| direct_full_context | 13 | 7 | 0 | 0 | 0 | 0 |
| studymate_retrieval | 12 | 7 | 1 | 0 | 0 | 0 |
- PASS: 7 provider failures per LLM method, and every attempt in them was HTTP 503/429
- PASS: exactly 1 application validation failure (StudyMate); the direct method has no validator
- PASS: 10 template runs (all Project Management) produced 4/5 questions
- PASS: no other failure types
- PASS: direct_full_context: 5 successful runs needed a transport retry, 0 needed a validation retry (reported 5/0)
- PASS: studymate_retrieval: 4 successful runs needed a transport retry, 2 needed a validation retry (reported 4/2)
- PASS: the application validation failure had 2 real responses (both rejected) and 2 provider 503s

Application validation failure detail:

- 20261204T133847Z studymate_retrieval ethics run 3: 4 HTTP attempts (2 were 503s); codes ['short_answer_count@None', 'topic_type_distribution@None', 'topic_type_distribution@None', 'topic_type_distribution@None']; error: QuizValidationError: Generated quiz failed validation: Expected 2 short-answer questions; got 5.; Topic 'Respect for Life, Law, and the Public Good' expected {'

## 3. Per-question automated checks re-computed

- PASS: 215 generated questions re-checked (found 215)
- PASS: re-computed per-question flags identical to the stored flags (0 mismatches)

## 4. Headline metrics re-derived from raw data

| Method | Valid / runs | Valid / provider-answered | Verbatim | On page | Supported | Median / mean latency (s) | Tokens in/out per OK quiz | Cost per OK quiz | Total spend |
|---|---|---|---|---|---|---|---|---|---|
| template | 10/20 | 10/20 | 90/90 | 90/90 | 90/90 | 0.009 / 0.010 | 0/0 | $0.00000 | $0.0000 |
| direct_full_context | 13/20 | 13/13 | 61/65 | 61/65 | 60/65 | 5.966 / 6.864 | 2541/764 | $0.00267 | $0.0347 |
| studymate_retrieval | 12/20 | 12/13 | 60/60 | 60/60 | 60/60 | 5.694 / 7.562 | 3154/1192 | $0.00393 | $0.0529 |

HTTP attempts: direct 32 (19 errors), StudyMate 36 (20 errors).

## 5. RESULTS.md figures match the raw data

- PASS: template valid 10/20
- PASS: direct valid 13/13
- PASS: StudyMate valid 12/13
- PASS: direct verbatim 61/65
- PASS: StudyMate verbatim 60/60
- PASS: direct supported 60/65
- PASS: template 90/90 verbatim
- PASS: direct median 5.97 / mean 6.86
- PASS: StudyMate median 5.69 / mean 7.56
- PASS: direct tokens 2,541 / 764
- PASS: StudyMate tokens 3,154 / 1,192
- PASS: direct cost $0.0027
- PASS: StudyMate cost $0.0039
- PASS: cost ratio +47%
- PASS: spend $0.035 + $0.053 ≈ $0.088
- PASS: 503 on 39 of 68 HTTP attempts
- PASS: template median 0.009 / mean 0.010 s
- PASS: RESULTS.md states `10/20`
- PASS: RESULTS.md states `13/13`
- PASS: RESULTS.md states `12/13`
- PASS: RESULTS.md states `61/65`
- PASS: RESULTS.md states `60/60`
- PASS: RESULTS.md states `5.97`
- PASS: RESULTS.md states `6.86`
- PASS: RESULTS.md states `5.69`
- PASS: RESULTS.md states `7.56`
- PASS: RESULTS.md states `2,541`
- PASS: RESULTS.md states `764`
- PASS: RESULTS.md states `3,154`
- PASS: RESULTS.md states `1,192`
- PASS: RESULTS.md states `$0.0027`
- PASS: RESULTS.md states `$0.0039`
- PASS: RESULTS.md states `+47%`
- PASS: RESULTS.md states `39 of 68`
- PASS: RESULTS.md states `$0.088`
- PASS: RESULTS.md states `0.009 / 0.010`
- PASS: StudyMate sends 32% of the ethics lecture text
- PASS: StudyMate sends 80% of the pm lecture text

## 6. Earlier AI-assisted quality-score arithmetic

- PASS: 49 scored items, each with a key entry (found 49)
- PASS: template: 9 items, mean 6.185/8 (reported 6.19)
- PASS: direct_full_context: 20 items, mean 7.750/8 (reported 7.75)
- PASS: studymate_retrieval: 20 items, mean 7.800/8 (reported 7.80)
- PASS: 45 blinded items + 4 unblinded supplement items

## 7. Human review (completed sheet, unblinding, published figures)

- PASS: completed sheet is byte-identical to the one returned by the reviewer
- PASS: 49 rows H01-H49, each in the human-review key
- PASS: human key maps one-to-one onto the 49 AI-scored items
- PASS: H01: human key and AI key agree on the method
- PASS: H01: valid scores and a justification
- PASS: H02: human key and AI key agree on the method
- PASS: H02: valid scores and a justification
- PASS: H03: human key and AI key agree on the method
- PASS: H03: valid scores and a justification
- PASS: H04: human key and AI key agree on the method
- PASS: H04: valid scores and a justification
- PASS: H05: human key and AI key agree on the method
- PASS: H05: valid scores and a justification
- PASS: H06: human key and AI key agree on the method
- PASS: H06: valid scores and a justification
- PASS: H07: human key and AI key agree on the method
- PASS: H07: valid scores and a justification
- PASS: H08: human key and AI key agree on the method
- PASS: H08: valid scores and a justification
- PASS: H09: human key and AI key agree on the method
- PASS: H09: valid scores and a justification
- PASS: H10: human key and AI key agree on the method
- PASS: H10: valid scores and a justification
- PASS: H11: human key and AI key agree on the method
- PASS: H11: valid scores and a justification
- PASS: H12: human key and AI key agree on the method
- PASS: H12: valid scores and a justification
- PASS: H13: human key and AI key agree on the method
- PASS: H13: valid scores and a justification
- PASS: H14: human key and AI key agree on the method
- PASS: H14: valid scores and a justification
- PASS: H15: human key and AI key agree on the method
- PASS: H15: valid scores and a justification
- PASS: H16: human key and AI key agree on the method
- PASS: H16: valid scores and a justification
- PASS: H17: human key and AI key agree on the method
- PASS: H17: valid scores and a justification
- PASS: H18: human key and AI key agree on the method
- PASS: H18: valid scores and a justification
- PASS: H19: human key and AI key agree on the method
- PASS: H19: valid scores and a justification
- PASS: H20: human key and AI key agree on the method
- PASS: H20: valid scores and a justification
- PASS: H21: human key and AI key agree on the method
- PASS: H21: valid scores and a justification
- PASS: H22: human key and AI key agree on the method
- PASS: H22: valid scores and a justification
- PASS: H23: human key and AI key agree on the method
- PASS: H23: valid scores and a justification
- PASS: H24: human key and AI key agree on the method
- PASS: H24: valid scores and a justification
- PASS: H25: human key and AI key agree on the method
- PASS: H25: valid scores and a justification
- PASS: H26: human key and AI key agree on the method
- PASS: H26: valid scores and a justification
- PASS: H27: human key and AI key agree on the method
- PASS: H27: valid scores and a justification
- PASS: H28: human key and AI key agree on the method
- PASS: H28: valid scores and a justification
- PASS: H29: human key and AI key agree on the method
- PASS: H29: valid scores and a justification
- PASS: H30: human key and AI key agree on the method
- PASS: H30: valid scores and a justification
- PASS: H31: human key and AI key agree on the method
- PASS: H31: valid scores and a justification
- PASS: H32: human key and AI key agree on the method
- PASS: H32: valid scores and a justification
- PASS: H33: human key and AI key agree on the method
- PASS: H33: valid scores and a justification
- PASS: H34: human key and AI key agree on the method
- PASS: H34: valid scores and a justification
- PASS: H35: human key and AI key agree on the method
- PASS: H35: valid scores and a justification
- PASS: H36: human key and AI key agree on the method
- PASS: H36: valid scores and a justification
- PASS: H37: human key and AI key agree on the method
- PASS: H37: valid scores and a justification
- PASS: H38: human key and AI key agree on the method
- PASS: H38: valid scores and a justification
- PASS: H39: human key and AI key agree on the method
- PASS: H39: valid scores and a justification
- PASS: H40: human key and AI key agree on the method
- PASS: H40: valid scores and a justification
- PASS: H41: human key and AI key agree on the method
- PASS: H41: valid scores and a justification
- PASS: H42: human key and AI key agree on the method
- PASS: H42: valid scores and a justification
- PASS: H43: human key and AI key agree on the method
- PASS: H43: valid scores and a justification
- PASS: H44: human key and AI key agree on the method
- PASS: H44: valid scores and a justification
- PASS: H45: human key and AI key agree on the method
- PASS: H45: valid scores and a justification
- PASS: H46: human key and AI key agree on the method
- PASS: H46: valid scores and a justification
- PASS: H47: human key and AI key agree on the method
- PASS: H47: valid scores and a justification
- PASS: H48: human key and AI key agree on the method
- PASS: H48: valid scores and a justification
- PASS: H49: human key and AI key agree on the method
- PASS: H49: valid scores and a justification
- PASS: template: human mean 6.519/8 = 81.5% (reported 6.52, 81%)
- PASS: template: human distractor mean 0.333 (reported 0.33)
- PASS: direct_full_context: human mean 7.750/8 = 96.9% (reported 7.75, 97%)
- PASS: direct_full_context: human distractor mean 1.583 (reported 1.58)
- PASS: studymate_retrieval: human mean 7.700/8 = 96.2% (reported 7.70, 96%)
- PASS: studymate_retrieval: human distractor mean 1.500 (reported 1.50)
- PASS: RESULTS.md states `6.52 (81%)`
- PASS: RESULTS.md states `7.75 (97%)`
- PASS: RESULTS.md states `7.70 (96%)`
- PASS: RESULTS.md states `0.33 (n=6)`
- PASS: RESULTS.md states `1.50 (n=12)`
- PASS: RESULTS.md states `41 of 49`
- PASS: RESULTS.md states `| +0.33 | 0.00 | −0.10 |`
- PASS: RESULTS.md states `45/49`
- PASS: RESULTS.md states `26/30`
- PASS: RESULTS.md states `97% and 96%`
- PASS: RESULTS.md states `| 81% | 97% | 96% |`

**Result: ALL CHECKS PASSED**
