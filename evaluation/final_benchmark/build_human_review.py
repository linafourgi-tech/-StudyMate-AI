"""Build the blinded human-review package for a human reviewer (offline, no API calls).

    .venv\\Scripts\\python -X utf8 -m evaluation.final_benchmark.build_human_review

Takes the same 49 items as the AI-assisted review (45 blinded + 4 previously unblinded template items),
re-shuffles them under new IDs (H01-H49), removes the app's internal citation tags such as "[p7-c1]"
(they would reveal which method wrote the item; every item's cited page is listed separately), and writes:

  review/human_review/HUMAN_REVIEW_WORKSHEET.md   instructions, rubric, the 49 items   (share)
  review/human_review/human_review_scores.csv     empty score sheet                    (share)
  review/human_review/LECTURE_PAGES.md            extracted text of every cited page   (share)
  review/human_review_key.json                    H-ID -> method mapping  (DO NOT share; not committed)
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from src.pdf_processor import extract_pdf

from .run_final_benchmark import LECTURES

HERE = Path(__file__).resolve().parent
REV = HERE / "review"
OUT = REV / "human_review"
SEED = 41  # different from the AI sheet's seed, so item order differs
TAG = re.compile(r"\s*\[(?:p\d+-c\d+)(?:\s*[,;]\s*p\d+-c\d+)*\]")
NAMES = {"ethics": "Ethics", "pm": "Project Management"}


def strip(text) -> str:
    return TAG.sub("", str(text or "")).strip()


def main() -> None:
    key = json.loads((REV / "review_key.json").read_text(encoding="utf-8"))
    rows = {}
    for raw in sorted((HERE / "results").glob("raw_*.jsonl")):
        batch = raw.stem.removeprefix("raw_")
        for line in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[(batch, r["method"], r["lecture"], str(r["run"]))] = r
    items = []
    for rid, k in sorted(key.items()):
        batch, run = k["run"].split("/")
        r = rows[(batch, k["method"], k["lecture"], run)]
        q = next(q for q in r["questions"] if q["question_id"] == k["question_id"])
        items.append((rid, k, q))
    random.Random(SEED).shuffle(items)

    OUT.mkdir(parents=True, exist_ok=True)
    hkey, md, pages = {}, [], {"ethics": set(), "pm": set()}
    rubric = (HERE.parent / "quality_rubric.md").read_text(encoding="utf-8")
    md += ["# StudyMate AI — blinded question-quality review", "",
           "**Reviewer:** ______  **Date:** ______", "",
           "Thank you for reviewing. You will score **49 quiz questions** generated from the two original lectures "
           "(Ethics, Project Management) by **three different methods**. Which method wrote each question is "
           "deliberately hidden. Please do **not** open the benchmark pull request, `evaluation/final_benchmark/results/`, "
           "or any other benchmark file until you have submitted your scores: those files identify the methods.", "",
           "## How to score", "",
           "1. For each item, check the question against the lecture. `LECTURE_PAGES.md` has the extracted text of every cited "
           "page, and you may also open the original PDFs.",
           "2. Score **Grounding, Correctness, Clarity, Distractors** 0, 1 or 2 using the rubric below. For **short-answer** items "
           "write `n/a` for Distractors.",
           "3. Judge the question as a student would see it. The *marked answer* is the answer the method claims is correct, and "
           "the *answer evidence* is the quotation it gave as support. The evidence may be wrong or not a real quotation; "
           "check it against the lecture.",
           "4. Enter scores and a short justification in `human_review_scores.csv` (one row per item ID). Leave a cell blank if "
           "you cannot judge it; do not guess a zero.",
           "5. Work independently: please don't use an AI assistant for scoring, so that this review stays independent of the "
           "existing AI-assisted scores.", "",
           "Notes: internal citation tags were removed from the question text for blinding (the cited page is listed under each "
           "item). Some items look alike or are identical because the same topic was asked more than once; score each one on its own.",
           "", "## Rubric (from `evaluation/quality_rubric.md`)", "", rubric.split("\n", 2)[2].strip(), "", "---", ""]
    csv_rows = []
    for i, (rid, k, q) in enumerate(items, 1):
        hid = f"H{i:02d}"
        hkey[hid] = {"ai_review_id": rid, **k}
        cited = [p for p in q.get("pages") or [] if isinstance(p, int)]
        pages[k["lecture"]].update(cited)
        md += [f"## {hid} — {NAMES[k['lecture']]} lecture — {'multiple choice' if q['question_type'] == 'mcq' else 'short answer'}",
               f"**Planned topic:** {strip(q.get('topic')).lstrip('!\"# ')}", "",
               f"**Question:** {strip(q.get('question'))}", ""]
        if q.get("options"):
            md += ["**Options:**"] + [f"- {strip(o)}" for o in q["options"]] + [""]
        md += [f"**Marked answer:** {strip(q.get('correct_answer'))}", "",
               f"**Answer evidence (as given):** {strip(q.get('answer_evidence'))}", "",
               f"**Cited page(s):** {', '.join(map(str, cited)) or 'none given'}", "", "---", ""]
        csv_rows.append({"item_id": hid, "lecture": NAMES[k["lecture"]], "question_type": q["question_type"],
                         "grounding_0_2": "", "correctness_0_2": "", "clarity_0_2": "",
                         "distractors_0_2": "n/a" if q["question_type"] == "short" else "",
                         "justification": "", "reviewer_initials": ""})
    (OUT / "HUMAN_REVIEW_WORKSHEET.md").write_text("\n".join(md), encoding="utf-8")
    with (OUT / "human_review_scores.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader(); w.writerows(csv_rows)
    lp = ["# Lecture pages cited by the review items", "",
          "Text as extracted by StudyMate's PDF reader (slide layout and images are not reproduced). Open the original PDFs if "
          "a page looks incomplete.", ""]
    for lec in ("ethics", "pm"):
        pdf = extract_pdf(LECTURES[lec].read_bytes(), LECTURES[lec].name)
        lp += [f"## {NAMES[lec]} lecture — `{LECTURES[lec].name}`", ""]
        for p in pdf.pages:
            if p.number in pages[lec]:
                lp += [f"### {NAMES[lec]}, page {p.number}", "", "\n\n".join(b.text for b in p.blocks), ""]
    (OUT / "LECTURE_PAGES.md").write_text("\n".join(lp), encoding="utf-8")
    (REV / "human_review_key.json").write_text(json.dumps(hkey, indent=1), encoding="utf-8")
    print(f"{len(items)} items -> {OUT}; key (do not share) -> {REV / 'human_review_key.json'}")


if __name__ == "__main__":
    main()
