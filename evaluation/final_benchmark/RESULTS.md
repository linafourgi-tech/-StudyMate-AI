# Final comparative benchmark — results (2026-12-04)

> **Status:** automated measurements are final and independently re-verified offline (`results/verification_report.md`, all checks passed). **Question-quality scores are human-reviewed**: an independent human reviewer (initials SA) scored all 49 items blind (`review/human_review/completed/`, validated and unblinded in `results/human_review_results.md`). The earlier AI-assisted scores are kept for comparison only.

**Code:** main `18f72c31cfaf54ec0825c73a19202ff8e9596172` · **Model:** Gemini `gemini-3.5-flash-lite`, temperature 0.2 ·
**Lectures:** the original Ethics (20 pp.) and Project Management (19 pp.) PDFs · **Batches:** `20261204T133847Z`, `20261204T135008Z`
(5 runs × 2 lectures × 2 LLM methods each, 40 LLM runs in total; template runs alongside) · Full tables: `results/tables_20261204T133847Z+20261204T135008Z.md`.
Methodology and limitations: `METHODOLOGY.md`.

## 1. Headline comparison (both lectures combined)

**A. Automated measurements**

| | Template (offline cloze) | Direct full-context LLM | StudyMate retrieval-grounded |
|---|---:|---:|---:|
| Valid quiz (3 MCQ + 2 short, well-formed), runs where the provider answered | 50% (10/20)¹ | 100% (13/13) | 92% (12/13)² |
| Runs lost to Gemini outages (HTTP 503 after retry) | 0/20 | 7/20 | 7/20 |
| Evidence quote verbatim in lecture | 100% (90/90) | 94% (61/65)³ | 100% (60/60)⁴ |
| Evidence on the cited page | 100% | 94% (61/65) | 100% (60/60) |
| Answer supported by its evidence (lexical) | 100% | 92% (60/65)³ | 100% (60/60) |
| Generation latency, median / mean (s) | 0.009 / 0.010 | 5.97 / 6.86 | 5.69 / 7.56 |
| Tokens per successful quiz, in / out (incl. retries) | 0 / 0 | 2,541 / 764 | 3,154 / 1,192 |
| Est. cost per successful quiz | $0 | $0.0027 | $0.0039 |
| Lecture text sent to Google per quiz | none (offline) | 100% of the lecture | 32% (Ethics) / 80% (PM) |

**B. Human-reviewed question quality** (8-point rubric `evaluation/quality_rubric.md`; one independent human reviewer, blinded to method; 49 items). *Not* an automated measurement.

| | Template | Direct full-context | StudyMate |
|---|---:|---:|---:|
| Items scored (MCQ + short) | 9 (6 + 3) | 20 (12 + 8) | 20 (12 + 8) |
| Grounding / Correctness / Clarity (0–2) | 2.00 / 2.00 / 1.67 | 2.00 / 2.00 / 2.00 | 2.00 / 2.00 / 2.00 |
| Distractors (MCQ only, 0–2) | 0.33 (n=6) | 1.58 (n=12) | 1.50 (n=12) |
| **Question quality /8 (human)** | **6.52 (81%)** | **7.75 (97%)** | **7.70 (96%)** |
| Items with full marks | 2/9 | 15/20 | 14/20 |
| *For comparison: earlier AI-assisted score /8 (single AI scorer, superseded)* | *6.19 (77%)* | *7.75 (97%)* | *7.80 (98%)* |

Human and AI scores agreed on all four criteria for 41 of 49 items and were never more than 1 point apart on any criterion (section 3a).

¹ The template generated 4 of 5 questions on every PM run: the PM cover page has no complete sentence to turn into a cloze item. It was 100% valid on Ethics.
² The one StudyMate application failure (Ethics, batch 1, run 3) is a *caught* error. Of its 4 HTTP attempts, 2 were provider 503s and 2 returned a quiz. Both returned quizzes failed validation (one validation retry is allowed); the final one contained 5 short-answer questions instead of 3 MCQ + 2 short. No quiz was shown. Only the final validation error is recorded, so the first rejection's reason is unknown. The direct method has no such check.
³ All 5 flagged direct-method items are **factually correct**. The model reformatted the quoted lecture text (rejoined list items or table cells with colons) or put the answer label in another table column, so the quote is no longer verbatim. This measures *quote fidelity*, not correctness.
⁴ StudyMate's 100% is enforced by design: its validator recovers verbatim quotes from the cited passage or rejects the quiz.

## 2. Failures: provider vs application

Every failed or incomplete run, classified from the raw attempt logs (`verify_results.py`, section 2):

| Method | Runs | Quiz produced and valid | Provider failure¹ | Application validation failure² | Invalid model output | Template shortfall³ |
|---|---:|---:|---:|---:|---:|---:|
| Template (offline) | 20 | 10 | 0 | 0 | 0 | 10 |
| Direct full-context LLM | 20 | 13 | 7 | 0 (no validator) | 0 | 0 |
| StudyMate retrieval-grounded | 20 | 12 | 7 | 1 | 0 | 0 |

¹ Every HTTP attempt in these runs returned 503 UNAVAILABLE (two attempts each: the call plus one transport retry). These failures say nothing about either method.
² StudyMate's evidence and format validator rejected the quiz after its one validation retry (footnote ² above).
³ The template produced 4 of 5 questions on every Project Management run (no complete sentence on the cover page).

Runs that succeeded after a transport retry (at least one 503 before success): direct 5, StudyMate 4. Runs that succeeded after a validation retry (two real responses, the first rejected by the validator): StudyMate 2 (batch 1 PM run 4, which also had a 503 first; batch 2 Ethics run 2). The direct method has no validation retry. The full per-attempt log is in `results/tables_20261204T133847Z+20261204T135008Z.md` and the raw `.jsonl` files; nothing was discarded.

## 3. What the evidence supports, and what it does not

**Supported**
* **Both LLM methods produce better questions than the template baseline** on these lectures: 97% and 96% vs 81% rubric quality (human-reviewed; the AI-assisted review found the same ordering). The template's questions are always grounded and correct (they copy a sentence), but their distractors are poor (human mean 0.33/2: "do not fit grammatically", "implausible in context"), and some stems carry duplicated slide or table text (clarity 1.67/2).
* **StudyMate's grounding guarantees hold in live use:** 60/60 questions carried a verbatim quote that is on the cited page. The direct method was correct in content but did not reliably quote verbatim (61/65), and nothing in it checks.
* **StudyMate sends less lecture text to the provider** (32% of Ethics, 80% of PM).
* **StudyMate costs more per quiz** (~$0.0039 vs ~$0.0027, about +47%) and uses more tokens. Its grounding rules, JSON schema and evidence fields enlarge the prompt and output, and on these short lectures the retrieved context is not much smaller than the whole lecture.

**Not supported (do not claim)**
* That StudyMate produces *higher-quality* questions than direct full-context generation, or the reverse: 7.70 vs 7.75 (human) on 20 items each, from one reviewer, is a difference of one distractor point and not meaningful. The two methods swap places between the human and AI scores (7.80 vs 7.75 AI).
* That either LLM method is faster: the latency distributions overlap (medians 5.7 s vs 6.0 s) and were affected by provider 503 retries.
* Any result for long lectures. Both lectures are about 11–14k characters, so they fit easily in a full-context prompt. The cost and privacy advantage of retrieval is expected to grow with document length, but that was **not tested**.

**Observed issues (all methods, recorded rather than hidden)**
* Gemini returned **HTTP 503 on 39 of 68 LLM HTTP attempts**. 14 of 40 LLM runs failed after the built-in retry: 7 per method, so both methods were affected equally.
* StudyMate asked for the **instructor's name** on the PM cover topic in both sampled StudyMate PM quizzes (2 of 2). It is grounded but has little learning value (tracked in issue #25).
* The direct method **ignored the planned cover topic** twice and asked about Change Management (p.16) instead. Its output was still labelled with the cover topic.
* Distractor quality is the weakest rubric criterion for both LLM methods (human: 1.58 direct, 1.50 StudyMate, of 2). Most Ethics MCQs from both methods had options that are "obviously unacceptable" practices.
* The human reviewer independently noted that the StudyMate instructor-name questions are "accurate but of limited conceptual learning value" (the rubric has no learning-value criterion, so they still score 8/8).

## 3a. Human review vs the earlier AI-assisted review

Full validation, unblinding and per-item comparison: `results/human_review_results.md` (generated by `analyze_human_review.py`, re-checked by `verify_results.py` section 7).

| /8 (mean) | Template | Direct full-context | StudyMate |
|---|---:|---:|---:|
| Human (SA) | 6.52 | 7.75 | 7.70 |
| AI-assisted (earlier, preliminary) | 6.19 | 7.75 | 7.80 |
| Difference (human − AI) | +0.33 | 0.00 | −0.10 |

| Criterion | Exact agreement | Mean (human − AI) |
|---|---:|---:|
| Grounding | 49/49 | 0.00 |
| Correctness | 45/49 | +0.08 |
| Clarity | 49/49 | 0.00 |
| Distractors (MCQ) | 26/30 | −0.13 |

* **Same conclusion:** both reviews rank both LLM methods well above the template and find no meaningful difference between the two LLM methods.
* **Where they differ (8 items, each by 1 point on one criterion):** the human gave full correctness to 4 template items the AI had marked down for an ambiguous blank, and was stricter on distractors for 2 template and 2 StudyMate MCQs. The net effect raises the template (+0.33) and lowers StudyMate slightly (−0.10).
* Agreement statistics are limited: the human gave every item 2 for grounding and correctness, so kappa is not informative for those criteria. Distractors: linear-weighted κ = 0.80.

## 4. For the report (one paragraph)

> We compared three ways of generating a five-question quiz (3 MCQ + 2 short answer) from the same two original lecture PDFs, using the same topic plan and model (Gemini 3.5 Flash-Lite, temperature 0.2). An offline template baseline that turns lecture sentences into fill-in-the-blank items was free and instant and always quoted the lecture, but its questions were weaker: 81% on our 8-point rubric in a blinded human review, mainly because of implausible or ungrammatical distractors. It also could not produce a full quiz for one lecture. Direct full-context prompting and StudyMate's retrieval-grounded pipeline both produced high-quality questions (97% and 96% respectively, 20 questions each, blinded human review; an earlier AI-assisted review gave 97% and 98%). We do not consider that difference meaningful. They differed instead in verifiability, data exposure and cost. Every StudyMate question carried a verbatim quotation found on the cited page (60/60), and its validator blocked one malformed quiz that the direct method would have had no way to detect. Direct prompting paraphrased quotations in 4 of 65 questions. StudyMate sent 32–80% of the lecture to the provider instead of 100%, but cost about 47% more per quiz ($0.0039 vs $0.0027), because of its longer grounding instructions and evidence fields. Provider outages (HTTP 503) affected both LLM methods equally. Results are limited to two short lectures, one model and a single human reviewer. Additional reviewers and a test on longer lectures are the next steps.

## 5. For the PowerPoint (one slide)

**How should a study app generate quiz questions?** (2 lectures · same plan · Gemini 3.5 Flash-Lite)

| | Template | Full-context LLM | **StudyMate (retrieval + validation)** |
|---|:-:|:-:|:-:|
| Question quality (rubric, blinded human review) | 81% | 97% | 96% |
| Verbatim, page-correct evidence | ✔ (copied) | 94% | **100%** |
| Malformed quiz detected | n/a | ✘ no check | **✔ caught** |
| Lecture text sent to the cloud | none | 100% | **32–80%** |
| Cost per quiz | $0 | $0.0027 | $0.0039 |
| Median generation time | <0.01 s | 6.0 s | 5.7 s |

*Takeaway:* LLMs beat templates on quality. Retrieval plus validation didn't raise quality further on short lectures (97% vs 96%, no meaningful difference), but it makes every answer verifiable and sends less of the lecture, at a small extra cost.

## 6. For the two-minute demo (script)

1. **(0:00–0:20) Problem.** "Students want practice questions they can trust. We compared three ways to generate them from the same lecture."
2. **(0:20–0:45) Template.** Show a template item, e.g. "*…deliver complex projects ___, on time…* — options: constraints / deliverable / descriptive / efficiently." Instant and free, but the distractors don't even fit the sentence (81% in our blinded human review).
3. **(0:45–1:10) Full-context LLM.** Good questions (97%, human-reviewed), but the "quotation" for the Change Management question is reworded, and nothing checks it.
4. **(1:10–1:45) StudyMate live.** Upload the Ethics PDF → Practice quiz → open a question's **Source passage (p. 4)**: the exact sentence the answer comes from. Mention that the validator rejects any quiz whose evidence isn't in the cited passage (it blocked one in our runs).
5. **(1:45–2:00) Trade-off.** "Same quality as full context on short lectures, every answer verifiable, less data sent, about $0.004 per quiz. Next: longer lectures and human reviewers."

## 7. Spend

Estimated Gemini spend for both batches: **$0.035** (direct) + **$0.053** (StudyMate) = **≈ $0.088**. These are estimates from provider-reported tokens at $0.30/$2.50 per 1M tokens, not billed charges. Failed 503 attempts reported 0 tokens.
