# Final comparative benchmark — methodology

**Question:** On the two original course lectures, how do three ways of generating a 5-question study quiz compare on
validity, grounding, quality, latency, cost and privacy?

| # | Method | What it is in this benchmark |
|---|---|---|
| 1 | **Template-based** (offline cloze) | `template_generator.py`: deterministic, no LLM, no network. For each planned topic it takes the first complete sentence of that topic's passages, blanks the most specific term (highest IDF across the lecture), and for MCQs adds three other specific terms with the same word ending as distractors. **Benchmark-only code, not part of the app.** |
| 2 | **Direct full-context LLM** | One Gemini call with the *entire* extracted lecture (page-marked) and a plain instruction to return the quiz as JSON with a page number and a verbatim evidence quote per question. No retrieval, no passage selection, no evidence validator and no validation retry. Transport retry on HTTP errors only (the service default). |
| 3 | **StudyMate retrieval-grounded** | The real app path at main `18f72c3`: `ui.study.new_practice` → personalization plan → `select_passages` → `generate_quiz` (grounding rules, chunk-ID citations, deterministic evidence validator, one validation retry). |

## What was held constant

| Factor | Value |
|---|---|
| Lectures | `2_Ethical principles and standards used in engineering practices (1).pdf` (20 pages) and `3_Project management, risk management, change management and applications in business life.pdf` (19 pages). SHA-256 hashes are recorded in each `results/meta_*.json`. |
| Lecture text | All three methods start from the **same app extraction** (`src.pdf_processor` → `src.text_chunker`). |
| Requirements | The **same topic and type plan** for all methods: StudyMate's own first-quiz plan for a new student (5 topics, 1 question each, medium difficulty, exactly 3 MCQ + 2 short answer; the type per topic comes from the app's `_allocate_short_answers`). |
| Model and settings (methods 2 and 3) | Gemini `gemini-3.5-flash-lite`, temperature 0.2, max output 3000 tokens for quiz generation, transport max retries 1. |
| Run order | Methods 2 and 3 alternate within each run (the order flips each time) with a pause between calls, so provider conditions affect both equally. |
| Price basis | $0.30 per 1M input tokens and $2.50 per 1M output tokens (Gemini 3.5 Flash-Lite standard paid tier, <https://ai.google.dev/gemini-api/docs/pricing>, checked 2026-12-03/04). Estimates, not billed charges. |

## Automated measurements (computed by `analyze.py`, identical for every method)

* **Failure classes** (from each run's attempt log): *provider failure* = every HTTP attempt returned 503/429/timeout, so no model output was received; *application validation failure* = the model answered but StudyMate's validator rejected the quiz after its one validation retry; *invalid model output* = unparseable JSON (direct method; none occurred); *template shortfall* = the template could not build every planned question.
* **Valid quiz output:** exactly 5 questions, 3 MCQ + 2 short; every MCQ has 4 distinct non-empty options and the marked answer is one of them; every short answer has a non-empty answer. Reported over all runs **and** over runs where the provider answered, so HTTP 503/429 outages are not counted as method failures.
* **Plan followed:** the (topic, type) pairs exactly match the plan.
* **Evidence verbatim in lecture:** after Unicode/quote/whitespace normalisation, every part of the answer-evidence quote (split at `...`) occurs in the extracted lecture text.
* **Evidence on cited page:** the same parts occur on the page(s) the question cites (direct: the model's `page`; StudyMate: the pages of the cited chunks; template: the source page).
* **Answer supported by evidence (lexical):** the evidence is verbatim *and* either contains the normalised answer or covers ≥ 60% of the answer's content words. This is a proxy, not a correctness judgement.
* **Latency:** wall-clock time for the generation call(s), including retries and the service's backoff. PDF extraction is shared by all methods and reported separately in `meta_*.json`.
* **Tokens and cost:** provider-reported token usage summed over every HTTP attempt of a run, including retries. Thinking tokens count as output.
* **Privacy proxy:** lecture characters placed in the provider request (StudyMate: the selected passages block; direct: the whole extracted lecture; template: 0).

## PRELIMINARY AI-assisted quality assessment (separate from the automated measurements)

* **Sample:** for each lecture, template run 1 plus the first two **successful** runs of each LLM method (5 questions per quiz): 45 blinded items. The template's Project Management runs were incomplete (4/5) and so were missed by this rule. Their 4 questions were scored afterwards **with the method known** (unblinded supplement S01–S04). Total: 49 items.
* **Blinding:** items are shuffled with a fixed seed into `review/blinded_review.md`; method labels are kept in `review/review_key.json`, which was not opened until scoring was finished.
* **Scorer:** Claude (an AI assistant), applying `evaluation/quality_rubric.md` (grounding, correctness, clarity, distractors; 0–2 each) against the extracted lecture text. **This is AI-assisted, not human-rated, and comes from a single scorer.** Blinding is imperfect: the template's cloze style is recognisable. The scorer also wrote the benchmark harness.
* Short-answer items have no distractors, so their 0–6 score is normalised to /8.
* **Status: preliminary.** The scores stay provisional until a human reviewer has re-scored the same 49 items.
* **Human review package** (`review/human_review/`, built by `build_human_review.py`): the same 49 items re-shuffled under new IDs (H01–H49), with the app's internal citation tags (e.g. `[p7-c1]`) removed so they don't reveal StudyMate, and with the text of every cited page. All 49 items, including the 4 supplement items, are blinded for the human reviewer.
* **Withheld until the human review is complete** (kept locally, not committed): the AI review sheet `review/blinded_review.md`, its method key `review/review_key.json`, the AI scores `review/quality_scores.json` and the human-review key `review/human_review_key.json`. Without these files, `analyze.py` omits the quality table and `verify_results.py` skips its quality section.
* **Residual blinding risk:** the raw result files (which must be kept) record every question with its method, so the human review also depends on the reviewer not opening the benchmark results before submitting scores. The template's fill-in-the-blank wording is recognisable regardless.

## Known limitations

* **Small sample:** two lectures, at most 5 runs per method per lecture per batch, and a single model. Differences of one or two runs are not statistically meaningful.
* **Short lectures:** both lectures are short (about 11–14k characters), so "full context" fits easily in the model's window. The cost and privacy differences would grow with longer lectures; that was not tested here.
* **Direct method prompt:** the direct prompt was written for this benchmark. Another prompt could do better or worse. It has no validator by design. Its output can look valid while still being wrong, which is why it is also quality-scored.
* **Template baseline:** an automatic cloze generator, not the project's hand-annotated `template_based_question` (that one needs a human to write each fact and distractor, so it cannot run on a PDF). Its weaknesses (trivial blanks, ungrammatical distractors) are inherent to cloze templates.
* **Lexical checks:** grounding checks are lexical. A verbatim quote can still be paired with a wrong answer; only the rubric review looks at that.
* **Provider instability:** Gemini returned HTTP 503 repeatedly during batch 1. Every attempt is logged in the raw files and reported, not hidden.
* **Not measured:** learning outcomes, real students, and manual quiz-preparation time.
