"""Validate, unblind and score the completed human review (offline, no API calls).

    .venv\\Scripts\\python -X utf8 -m evaluation.final_benchmark.analyze_human_review

Reads the reviewer's completed sheet exactly as returned (never modified):
  review/human_review/completed/human_review_scores_SA.csv
and the method keys review/human_review_key.json (H-ID -> method, AI-review ID) and review/quality_scores.json
(preliminary AI scores). Writes results/human_review_results.md and results/human_review_summary.json.

Scoring is identical to the AI-assisted review: each criterion 0-2; Distractors only for MCQs; the item total is
normalised to /8 (sum / (2 x number of criteria) x 8), so a short answer's 0-6 counts the same as an MCQ's 0-8.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE / "review"
RES = HERE / "results"
COMPLETED = REV / "human_review" / "completed" / "human_review_scores_SA.csv"
WORKSHEET = REV / "human_review" / "HUMAN_REVIEW_WORKSHEET.md"
METHODS = ("template", "direct_full_context", "studymate_retrieval")
LABEL = {"template": "Template", "direct_full_context": "Direct full-context", "studymate_retrieval": "StudyMate"}
NAMES = {"ethics": "Ethics", "pm": "Project Management"}
CRIT = (("grounding", "grounding_0_2"), ("correctness", "correctness_0_2"), ("clarity", "clarity_0_2"),
        ("distractors", "distractors_0_2"))


def norm8(vals: list[int]) -> float:
    return sum(vals) / (2 * len(vals)) * 8


def load_raw_types() -> dict:
    out = {}
    for raw in sorted(RES.glob("raw_*.jsonl")):
        batch = raw.stem.removeprefix("raw_")
        for line in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            for q in r.get("questions") or []:
                out[(batch, r["method"], r["lecture"], str(r["run"]), q["question_id"])] = q["question_type"]
    return out


def weighted_kappa(a: list[int], b: list[int], k: int = 3) -> float | None:
    """Linear-weighted Cohen's kappa for 0..k-1 ordinal scores (None if undefined)."""
    n = len(a)
    if not n:
        return None
    w = lambda i, j: abs(i - j) / (k - 1)
    obs = sum(w(x, y) for x, y in zip(a, b)) / n
    pa = [a.count(i) / n for i in range(k)]
    pb = [b.count(i) / n for i in range(k)]
    exp = sum(pa[i] * pb[j] * w(i, j) for i in range(k) for j in range(k))
    return None if exp == 0 else 1 - obs / exp


def main() -> int:
    problems: list[str] = []
    checks: list[str] = []

    def ok(cond: bool, label: str) -> None:
        checks.append(f"- {'PASS' if cond else 'FAIL'}: {label}")
        if not cond:
            problems.append(label)

    raw_bytes = COMPLETED.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    hkey = json.loads((REV / "human_review_key.json").read_text(encoding="utf-8"))
    ai = json.loads((REV / "quality_scores.json").read_text(encoding="utf-8"))["scores"]
    qtypes = load_raw_types()
    sheet = WORKSHEET.read_text(encoding="utf-8")
    sheet_items = {m.group(1): (m.group(2), m.group(3)) for m in
                   re.finditer(r"^## (H\d\d) — (.+?) lecture — (multiple choice|short answer)$", sheet, re.M)}

    with COMPLETED.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames
        rows = list(reader)

    # ---- 1. Structure and completeness -------------------------------------------
    ok(header == ["item_id", "lecture", "question_type", "grounding_0_2", "correctness_0_2", "clarity_0_2",
                  "distractors_0_2", "justification", "reviewer_initials"], "header unchanged from the blank sheet")
    ids = [r["item_id"].strip() for r in rows]
    ok(len(rows) == 49, f"49 rows (found {len(rows)})")
    ok(ids == [f"H{i:02d}" for i in range(1, 50)], "item IDs are exactly H01-H49, in order, no duplicates")
    ok(set(ids) == set(hkey), "every item ID has a key entry")
    blanks, leading_space = [], []
    items = []
    for r in rows:
        hid = r["item_id"].strip()
        k = hkey[hid]
        batch, run = k["run"].split("/")
        qt = qtypes[(batch, k["method"], k["lecture"], run, k["question_id"])]
        ok(r["lecture"] == NAMES[k["lecture"]] and r["question_type"] == qt
           and sheet_items.get(hid) == (NAMES[k["lecture"]], "multiple choice" if qt == "mcq" else "short answer"),
           f"{hid}: lecture/type match the worksheet, the key and the raw question ({r['lecture']}, {r['question_type']})")
        sc = {}
        for name, col in CRIT:
            v = r[col].strip()
            if name == "distractors" and qt == "short":
                ok(v.lower() == "n/a", f"{hid}: short answer has Distractors = n/a")
                sc[name] = None
                continue
            if v == "":
                blanks.append(f"{hid}.{name}")
                sc[name] = None
                continue
            ok(v in {"0", "1", "2"}, f"{hid}: {name} is 0, 1 or 2 (found {v!r})")
            sc[name] = int(v) if v in {"0", "1", "2"} else None
        ok(bool(r["justification"].strip()), f"{hid}: justification present")
        ok(r["reviewer_initials"].strip() == "SA", f"{hid}: reviewer initials present")
        if r["justification"][:1] == " ":
            leading_space.append(hid)
        crit = [sc[c] for c, _ in CRIT if sc[c] is not None]
        a = ai[k["ai_review_id"]]
        ai_crit = [a[c] for c, _ in CRIT if a.get(c) is not None]
        items.append({"hid": hid, "method": k["method"], "lecture": k["lecture"], "type": qt, "ai_id": k["ai_review_id"],
                      "supplement": bool(k.get("unblinded_supplement")), "h": sc, "h8": norm8(crit),
                      "ai": {c: a.get(c) for c, _ in CRIT}, "ai8": norm8(ai_crit), "just": r["justification"]})
    ok(not blanks, f"no blank score cells ({', '.join(blanks) or 'none'})")
    ok(len({i["ai_id"] for i in items}) == 49 and set(ai) == {i["ai_id"] for i in items},
       "the 49 human items map one-to-one onto the 49 AI-scored items")

    # ---- 2. Per-method scores ----------------------------------------------------
    agg = {}
    for m in METHODS:
        its = [i for i in items if i["method"] == m]
        mcq = [i for i in its if i["type"] == "mcq"]
        agg[m] = {
            "n": len(its), "n_mcq": len(mcq), "n_short": len(its) - len(mcq),
            "human": {c: st.mean(i["h"][c] for i in (mcq if c == "distractors" else its)) for c, _ in CRIT},
            "ai": {c: st.mean(i["ai"][c] for i in (mcq if c == "distractors" else its)) for c, _ in CRIT},
            "human8": st.mean(i["h8"] for i in its), "ai8": st.mean(i["ai8"] for i in its),
            "human8_by_lecture": {l: st.mean(i["h8"] for i in its if i["lecture"] == l) for l in NAMES
                                  if any(i["lecture"] == l for i in its)},
            "human_full_marks": sum(1 for i in its if i["h8"] == 8),
            "human_mcq8": st.mean(i["h8"] for i in mcq) if mcq else None,
            "human_short8": st.mean(i["h8"] for i in its if i["type"] == "short") if len(its) > len(mcq) else None,
        }
    # The 4 template items the AI scorer saw unblinded (blinded for the human reviewer).
    supp = [i for i in items if i["supplement"]]

    # ---- 3. Human vs AI agreement ------------------------------------------------
    agree = {}
    for c, _ in CRIT:
        pairs = [(i["h"][c], i["ai"][c]) for i in items if i["h"][c] is not None and i["ai"][c] is not None]
        h, a = [p[0] for p in pairs], [p[1] for p in pairs]
        agree[c] = {"n": len(pairs), "exact": sum(x == y for x, y in pairs), "within1": sum(abs(x - y) <= 1 for x, y in pairs),
                    "mad": st.mean(abs(x - y) for x, y in pairs), "human_minus_ai": st.mean(x - y for x, y in pairs),
                    "kappa_w": weighted_kappa(h, a)}
    diffs = [i for i in items if any(i["h"][c] != i["ai"][c] for c, _ in CRIT)]
    item_exact = 49 - len(diffs)

    # Method ranking by human score.
    rank_h = sorted(METHODS, key=lambda m: -agg[m]["human8"])
    rank_a = sorted(METHODS, key=lambda m: -agg[m]["ai8"])

    # ---- Report ------------------------------------------------------------------
    f2 = lambda x: f"{x:.2f}"
    L = ["# Human review — validation, unblinding and results", "",
         "Generated by `analyze_human_review.py` (offline). Reviewer: **SA** (independent human reviewer), blinded worksheet "
         "`review/human_review/HUMAN_REVIEW_WORKSHEET.md`, 49 items H01–H49. The completed sheet is stored unmodified as "
         f"`review/human_review/completed/human_review_scores_SA.csv` (SHA-256 `{sha}`).", "",
         "## 1. Validation of the completed sheet", ""] + checks + [
         "", f"Data-quality note (not changed): {len(leading_space)} justifications begin with a space and appear to start "
         f"mid-sentence ({', '.join(leading_space)}); their scores are unaffected. Justifications are kept exactly as written.", "",
         "## 2. Human-reviewed quality by method (unblinded)", "",
         "| Rubric (mean, 0–2 each) | " + " | ".join(LABEL[m] for m in METHODS) + " |", "|---|---:|---:|---:|"]
    row = lambda name, fn: L.append(f"| {name} | " + " | ".join(fn(agg[m]) for m in METHODS) + " |")
    row("Items (MCQ + short)", lambda a: f"{a['n']} ({a['n_mcq']} + {a['n_short']})")
    for c, _ in CRIT[:3]:
        row(c.capitalize(), lambda a, c=c: f2(a["human"][c]))
    row("Distractors (MCQ only)", lambda a: f"{f2(a['human']['distractors'])} (n={a['n_mcq']})")
    row("**Question quality /8**", lambda a: f"**{f2(a['human8'])}** ({100 * a['human8'] / 8:.0f}%)")
    row("— MCQ items /8", lambda a: f2(a["human_mcq8"]) if a["human_mcq8"] is not None else "n/a")
    row("— Short-answer items /8", lambda a: f2(a["human_short8"]) if a["human_short8"] is not None else "n/a")
    row("— Ethics /8", lambda a: f2(a["human8_by_lecture"]["ethics"]) if "ethics" in a["human8_by_lecture"] else "n/a")
    row("— Project Management /8", lambda a: f2(a["human8_by_lecture"]["pm"]) if "pm" in a["human8_by_lecture"] else "n/a")
    row("Items with full marks", lambda a: f"{a['human_full_marks']}/{a['n']}")
    L += ["", "## 3. Human vs preliminary AI-assisted scores", "",
          "| /8 (mean) | " + " | ".join(LABEL[m] for m in METHODS) + " |", "|---|---:|---:|---:|"]
    row("Human (SA)", lambda a: f2(a["human8"]))
    row("AI-assisted (preliminary)", lambda a: f2(a["ai8"]))
    row("Difference (human − AI)", lambda a: f"{a['human8'] - a['ai8']:+.2f}")
    for c, _ in CRIT:
        row(f"{c.capitalize()}: human / AI", lambda a, c=c: f"{f2(a['human'][c])} / {f2(a['ai'][c])}")
    L += ["", f"Ranking by human score: {' > '.join(LABEL[m] for m in rank_h)}. Ranking by AI score: "
          f"{' > '.join(LABEL[m] for m in rank_a)}.", "",
          "**Per-criterion agreement (49 items; Distractors over the 30 MCQs)**", "",
          "| Criterion | Pairs | Exact agreement | Within 1 point | Mean abs. difference | Mean (human − AI) | Linear-weighted κ |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for c, _ in CRIT:
        g = agree[c]
        kap = "undefined (no variance)" if g["kappa_w"] is None else f"{g['kappa_w']:.2f}"
        L.append(f"| {c.capitalize()} | {g['n']} | {g['exact']}/{g['n']} ({100 * g['exact'] / g['n']:.0f}%) | "
                 f"{g['within1']}/{g['n']} | {g['mad']:.2f} | {g['human_minus_ai']:+.2f} | {kap} |")
    L += ["", f"All four criteria identical on {item_exact}/49 items. Items where any criterion differs:", "",
          "| Item | AI ID | Method | Lecture | Type | Human G/C/Cl/D | AI G/C/Cl/D | Human /8 | AI /8 |", "|---|---|---|---|---|---|---|---:|---:|"]
    s = lambda d: "/".join("–" if d[c] is None else str(d[c]) for c, _ in CRIT)
    for i in diffs:
        L.append(f"| {i['hid']} | {i['ai_id']} | {LABEL[i['method']]} | {NAMES[i['lecture']]} | {i['type']} | {s(i['h'])} | {s(i['ai'])} | "
                 f"{f2(i['h8'])} | {f2(i['ai8'])} |")
    L += ["", f"Template items the AI scorer saw unblinded (S01–S04; blinded for the human reviewer): human mean "
          f"{f2(st.mean(i['h8'] for i in supp))}/8, AI mean {f2(st.mean(i['ai8'] for i in supp))}/8.", "",
          "## 4. Full unblinded item list", "",
          "| Item | AI ID | Method | Lecture | Type | Human G/C/Cl/D | Human /8 | AI /8 | Reviewer justification (verbatim) |",
          "|---|---|---|---|---|---|---:|---:|---|"]
    for i in sorted(items, key=lambda i: (METHODS.index(i["method"]), i["hid"])):
        L.append(f"| {i['hid']} | {i['ai_id']} | {LABEL[i['method']]} | {NAMES[i['lecture']]} | {i['type']} | {s(i['h'])} | "
                 f"{f2(i['h8'])} | {f2(i['ai8'])} | {i['just'].replace('|', '/')} |")
    L += ["", f"**Result: {'ALL CHECKS PASSED' if not problems else f'{len(problems)} PROBLEM(S)'}**", ""]
    RES.mkdir(exist_ok=True)
    (RES / "human_review_results.md").write_text("\n".join(L), encoding="utf-8")
    summary = {"reviewer_initials": "SA", "completed_sheet_sha256": sha, "items": 49, "problems": problems,
               "methods": agg, "agreement": agree, "items_all_criteria_identical": item_exact,
               "rank_human": rank_h, "rank_ai": rank_a, "justifications_with_leading_space": leading_space}
    (RES / "human_review_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(L))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
