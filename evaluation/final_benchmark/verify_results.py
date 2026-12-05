"""Independent, offline verification of the recorded benchmark (no API calls).

    .venv\\Scripts\\python -X utf8 -m evaluation.final_benchmark.verify_results

Re-derives every reported metric directly from results/raw_*.jsonl, without using analyze.py's
aggregation. It re-runs the per-question automated checks against a fresh offline extraction of
the lecture PDFs, checks token/cost arithmetic and run bookkeeping, classifies every failure, and
confirms that each headline figure in RESULTS.md matches. Writes results/verification_report.md
and exits non-zero on any mismatch.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.pdf_processor import extract_pdf

from .run_final_benchmark import LECTURES, check_question, norm

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
problems: list[str] = []
lines: list[str] = ["# Verification report (offline, no API calls)", ""]


HUMAN_SHEET_SHA256 = "b5a5c9104689761aeede9262aa0b6c256bbb731bff78f746cf8bc5c72746bfba"  # as returned by the reviewer, 2026-12-05

def ok(cond: bool, msg: str) -> None:
    lines.append(f"- {'PASS' if cond else '**FAIL**'}: {msg}")
    if not cond:
        problems.append(msg)


PROVIDER = ("LLMUnavailableError", "LLMRateLimitError", "LLMTimeoutError")


def classify(r: dict) -> str:
    if r["method"] == "template":
        return "ok" if r["status"] == "OK" else "template_generation_shortfall"
    if r["status"] == "OK":
        return "ok"
    err = r.get("error") or ""
    if r["status"] == "FAILED" and any(p in err for p in PROVIDER):
        return "provider_failure"
    if "QuizValidationError" in err:
        return "application_validation_failure"
    if r["status"] == "INVALID_OUTPUT":
        return "invalid_model_output"
    return "other_failure"


def main() -> int:
    global lines
    raws = sorted(RES.glob("raw_*.jsonl"))
    rows = []
    for raw in raws:
        stamp = raw.stem.removeprefix("raw_")
        meta = json.loads((RES / f"meta_{stamp}.json").read_text(encoding="utf-8"))
        for line in raw.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append({**json.loads(line), "batch": stamp, "_meta": meta})

    # ---- 1. Bookkeeping ------------------------------------------------------------
    lines += ["## 1. Run bookkeeping", ""]
    ok(len(raws) == 2, f"2 raw batch files found ({[r.name for r in raws]})")
    ok(len(rows) == 60, f"60 recorded runs (found {len(rows)})")
    per = Counter((r["batch"], r["method"], r["lecture"]) for r in rows)
    ok(set(per.values()) == {5} and len(per) == 12, "every (batch, method, lecture) has exactly 5 runs")
    keys = Counter((r["batch"], r["method"], r["lecture"], r["run"]) for r in rows)
    ok(max(keys.values()) == 1, "no duplicate (batch, method, lecture, run) records")
    metas = {r["batch"]: r["_meta"] for r in rows}
    ok(len({m["commit"] for m in metas.values()}) == 1 and next(iter(metas.values()))["commit"].startswith("18f72c3"),
       "both batches ran on commit 18f72c3")
    ok(all(m["model"] == "gemini-3.5-flash-lite" and m["temperature_default"] == 0.2 for m in metas.values()),
       "both batches used gemini-3.5-flash-lite at temperature 0.2")
    for key, path in LECTURES.items():
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        ok(all(m["lectures"][key]["sha256"] == sha for m in metas.values()), f"{key}: lecture PDF SHA-256 unchanged ({sha[:12]}…)")
    for r in rows:
        if r["method"] == "template":
            continue
        log = r.get("attempt_log", [])
        if len(log) != r["http_attempts"] or sum(a.get("in_tok", 0) for a in log) != r["in_tok"] \
                or sum(a.get("out_tok", 0) for a in log) != r["out_tok"]:
            ok(False, f"attempt log/token sums inconsistent for {r['batch']}/{r['method']}/{r['lecture']}/{r['run']}")
    ok(True, "attempt logs match recorded attempt counts and token totals for all 40 LLM runs") if not any(
        "attempt log" in p for p in problems) else None
    status_shape = all((r["status"] in ("OK", "PARTIAL")) == bool(r.get("questions")) for r in rows)
    ok(status_shape, "every OK/PARTIAL run has questions; every FAILED run has none")

    # ---- 2. Failure classification -------------------------------------------------
    lines += ["", "## 2. Failure classification (provider vs application)", "",
              "| Method | OK | Provider failure (HTTP 503/429 after retry) | Application validation failure | Invalid model output | Template shortfall | Other |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    cls = defaultdict(Counter)
    for r in rows:
        cls[r["method"]][classify(r)] += 1
    for m in ("template", "direct_full_context", "studymate_retrieval"):
        c = cls[m]
        lines.append(f"| {m} | {c['ok']} | {c['provider_failure']} | {c['application_validation_failure']} | "
                     f"{c['invalid_model_output']} | {c['template_generation_shortfall']} | {c['other_failure']} |")
    for r in rows:
        if classify(r) == "provider_failure":
            if not all((not a.get("ok")) and ("503" in a.get("error", "") or "429" in a.get("error", "")) for a in r["attempt_log"]):
                ok(False, f"provider failure without all-5xx/429 attempts: {r['batch']}/{r['method']}/{r['lecture']}/{r['run']}")
    ok(cls["direct_full_context"]["provider_failure"] == 7 and cls["studymate_retrieval"]["provider_failure"] == 7,
       "7 provider failures per LLM method, and every attempt in them was HTTP 503/429")
    ok(cls["studymate_retrieval"]["application_validation_failure"] == 1 and cls["direct_full_context"]["application_validation_failure"] == 0,
       "exactly 1 application validation failure (StudyMate); the direct method has no validator")
    ok(cls["template"]["template_generation_shortfall"] == 10, "10 template runs (all Project Management) produced 4/5 questions")
    ok(sum(c["other_failure"] + c["invalid_model_output"] for c in cls.values()) == 0, "no other failure types")
    def real(r): return sum(1 for a in r.get("attempt_log", []) if a.get("ok"))
    def five(r): return sum(1 for a in r.get("attempt_log", []) if not a.get("ok"))
    for m, want_t, want_v in (("direct_full_context", 5, 0), ("studymate_retrieval", 4, 2)):
        okr = [r for r in rows if r["method"] == m and r["status"] == "OK"]
        t = sum(1 for r in okr if five(r) > 0); v = sum(1 for r in okr if real(r) > 1)
        ok((t, v) == (want_t, want_v), f"{m}: {t} successful runs needed a transport retry, {v} needed a validation retry (reported {want_t}/{want_v})")
    sm_fail = [r for r in rows if classify(r) == "application_validation_failure"]
    ok(len(sm_fail) == 1 and real(sm_fail[0]) == 2 and five(sm_fail[0]) == 2,
       "the application validation failure had 2 real responses (both rejected) and 2 provider 503s")
    lines += ["", "Application validation failure detail:", ""]
    for r in rows:
        if classify(r) == "application_validation_failure":
            lines.append(f"- {r['batch']} {r['method']} {r['lecture']} run {r['run']}: {r['http_attempts']} HTTP attempts "
                         f"({sum(1 for a in r['attempt_log'] if not a.get('ok'))} were 503s); codes {r.get('validator_codes')}; "
                         f"error: {r['error'][:160]}")

    # ---- 3. Re-run per-question checks against a fresh extraction ---------------
    lines += ["", "## 3. Per-question automated checks re-computed", ""]
    texts = {}
    for key, path in LECTURES.items():
        pdf = extract_pdf(path.read_bytes(), path.name)
        page_text = {p.number: norm(" ".join(b.text for b in p.blocks)) for p in pdf.pages}
        texts[key] = (page_text, norm(" ".join(page_text.values())))
    mism = 0; total_q = 0
    for r in rows:
        for q, stored in zip(r.get("questions") or [], (r.get("checks") or {}).get("per_question", [])):
            total_q += 1
            if check_question(q, *texts[r["lecture"]]) != stored:
                mism += 1
    ok(total_q == 215, f"215 generated questions re-checked (found {total_q})")
    ok(mism == 0, f"re-computed per-question flags identical to the stored flags ({mism} mismatches)")

    # ---- 4. Recompute headline metrics ---------------------------------------------
    price = next(iter(metas.values()))["price_usd_per_million"]
    lines += ["", "## 4. Headline metrics re-derived from raw data", "",
              "| Method | Valid / runs | Valid / provider-answered | Verbatim | On page | Supported | Median / mean latency (s) | Tokens in/out per OK quiz | Cost per OK quiz | Total spend |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    derived = {}
    for m in ("template", "direct_full_context", "studymate_retrieval"):
        rs = [r for r in rows if r["method"] == m]
        answered = [r for r in rs if classify(r) != "provider_failure"]
        valid = [r for r in rs if r.get("checks") and r["checks"]["quiz_valid"]]
        qs = [c for r in rs for c in (r.get("checks") or {}).get("per_question", [])]
        okr = [r for r in rs if r["status"] == "OK"]
        latr = [r["latency_s"] for r in rs if r["status"] == "OK" or (m == "template" and r.get("checks"))]
        latr.sort(); n = len(latr)
        median = (latr[n // 2] if n % 2 else (latr[n // 2 - 1] + latr[n // 2]) / 2) if n else None
        cost = lambda r: (r["in_tok"] * price["input"] + r["out_tok"] * price["output"]) / 1e6
        d = {"valid": (len(valid), len(rs)), "valid_answered": (len([r for r in answered if r in valid]), len(answered)),
             "verbatim": (sum(c["evidence_verbatim_in_lecture"] for c in qs), len(qs)),
             "onpage": (sum(c["evidence_on_cited_page"] for c in qs), len(qs)),
             "supported": (sum(c["answer_supported_by_evidence"] for c in qs), len(qs)),
             "median": median, "mean": sum(latr) / n if n else None,
             "tin": sum(r["in_tok"] for r in okr) / len(okr) if okr else 0, "tout": sum(r["out_tok"] for r in okr) / len(okr) if okr else 0,
             "cost_ok": sum(cost(r) for r in okr) / len(okr) if okr else 0, "spend": sum(cost(r) for r in rs),
             "http": sum(r.get("http_attempts", 0) for r in rs), "http_err": sum(1 for r in rs for a in r.get("attempt_log", []) if not a.get("ok"))}
        derived[m] = d
        f = lambda t: f"{t[0]}/{t[1]}"
        lines.append(f"| {m} | {f(d['valid'])} | {f(d['valid_answered'])} | {f(d['verbatim'])} | {f(d['onpage'])} | {f(d['supported'])} | "
                     f"{d['median']:.3f} / {d['mean']:.3f} | {d['tin']:.0f}/{d['tout']:.0f} | ${d['cost_ok']:.5f} | ${d['spend']:.4f} |")
    lines.append(f"\nHTTP attempts: direct {derived['direct_full_context']['http']} ({derived['direct_full_context']['http_err']} errors), "
                 f"StudyMate {derived['studymate_retrieval']['http']} ({derived['studymate_retrieval']['http_err']} errors).")

    # ---- 5. Compare with the figures written in RESULTS.md -------------------------
    lines += ["", "## 5. RESULTS.md figures match the raw data", ""]
    doc = (HERE / "RESULTS.md").read_text(encoding="utf-8")
    D, S, T = derived["direct_full_context"], derived["studymate_retrieval"], derived["template"]
    http_total = D["http"] + S["http"]; err_total = D["http_err"] + S["http_err"]
    expect = {
        "template valid 10/20": T["valid_answered"] == (10, 20),
        "direct valid 13/13": D["valid_answered"] == (13, 13),
        "StudyMate valid 12/13": S["valid_answered"] == (12, 13),
        "direct verbatim 61/65": D["verbatim"] == (61, 65),
        "StudyMate verbatim 60/60": S["verbatim"] == (60, 60),
        "direct supported 60/65": D["supported"] == (60, 65),
        "template 90/90 verbatim": T["verbatim"] == (90, 90),
        "direct median 5.97 / mean 6.86": f"{D['median']:.2f}" == "5.97" and f"{D['mean']:.2f}" == "6.86",
        "StudyMate median 5.69 / mean 7.56": f"{S['median']:.2f}" == "5.69" and f"{S['mean']:.2f}" == "7.56",
        "direct tokens 2,541 / 764": round(D["tin"]) == 2541 and round(D["tout"]) == 764,
        "StudyMate tokens 3,154 / 1,192": round(S["tin"]) == 3154 and round(S["tout"]) == 1192,
        "direct cost $0.0027": f"{D['cost_ok']:.4f}" == "0.0027",
        "StudyMate cost $0.0039": f"{S['cost_ok']:.4f}" == "0.0039",
        "cost ratio +47%": round(100 * (S["cost_ok"] / D["cost_ok"] - 1)) == 47,
        "spend $0.035 + $0.053 ≈ $0.088": f"{D['spend']:.3f}" == "0.035" and f"{S['spend']:.3f}" == "0.053"
                                            and f"{D['spend'] + S['spend']:.3f}" == "0.088",
        "503 on 39 of 68 HTTP attempts": (err_total, http_total) == (39, 68),
        "template median 0.009 / mean 0.010 s": f"{T['median']:.3f}" == "0.009" and f"{T['mean']:.3f}" == "0.010",
    }
    for label, cond in expect.items():
        ok(cond, label)
    for literal in ["10/20", "13/13", "12/13", "61/65", "60/60", "5.97", "6.86", "5.69", "7.56", "2,541", "764", "3,154", "1,192",
                    "$0.0027", "$0.0039", "+47%", "39 of 68", "$0.088", "0.009 / 0.010"]:
        ok(literal in doc, f"RESULTS.md states `{literal}`")
    # Privacy figures: StudyMate context share of the lecture.
    for lec, pct in (("ethics", 32), ("pm", 80)):
        rs = [r for r in rows if r["method"] == "studymate_retrieval" and r["lecture"] == lec and r["status"] == "OK"]
        share = sum(r["context_chars"] for r in rs) / len(rs) / next(iter(metas.values()))["lectures"][lec]["full_lecture_chars"]
        ok(round(100 * share) == pct and f"{pct}%" in doc, f"StudyMate sends {pct}% of the {lec} lecture text")

    # ---- 6. Quality-score arithmetic ---------------------------------------------
    lines += ["", "## 6. Earlier AI-assisted quality-score arithmetic", ""]
    if not (HERE / "review" / "review_key.json").exists() or not (HERE / "review" / "quality_scores.json").exists():
        lines.append("- SKIPPED: AI-review key and scores are withheld until the blinded human review is complete.")
        lines += ["", f"**Result: {'ALL CHECKS PASSED' if not problems else f'{len(problems)} PROBLEM(S)'}** (quality section skipped)"]
        (RES / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 1 if problems else 0
    key = json.loads((HERE / "review" / "review_key.json").read_text(encoding="utf-8"))
    scores = json.loads((HERE / "review" / "quality_scores.json").read_text(encoding="utf-8"))["scores"]
    ok(set(key) == set(scores) and len(scores) == 49, f"49 scored items, each with a key entry (found {len(scores)})")
    by = defaultdict(list)
    for rid, s in scores.items():
        crit = [s["grounding"], s["correctness"], s["clarity"]] + ([s["distractors"]] if s["distractors"] is not None else [])
        by[key[rid]["method"]].append(sum(crit) / (2 * len(crit)) * 8)
    for m, want, n in (("template", "6.19", 9), ("direct_full_context", "7.75", 20), ("studymate_retrieval", "7.80", 20)):
        got = sum(by[m]) / len(by[m])
        ok(f"{got:.2f}" == want and len(by[m]) == n, f"{m}: {len(by[m])} items, mean {got:.3f}/8 (reported {want})")
    blinded_items = sum(1 for v in key.values() if not v.get("unblinded_supplement"))
    ok(blinded_items == 45, f"45 blinded items + {49 - blinded_items} unblinded supplement items")

    # ---- 7. Human review: integrity, unblinding and published figures ----------------
    lines += ["", "## 7. Human review (completed sheet, unblinding, published figures)", ""]
    import csv
    sheet = HERE / "review" / "human_review" / "completed" / "human_review_scores_SA.csv"
    hkey = json.loads((HERE / "review" / "human_review_key.json").read_text(encoding="utf-8"))
    ok(hashlib.sha256(sheet.read_bytes()).hexdigest() == HUMAN_SHEET_SHA256, "completed sheet is byte-identical to the one returned by the reviewer")
    with sheet.open(encoding="utf-8-sig", newline="") as fh:
        hrows = list(csv.DictReader(fh))
    ok([r["item_id"] for r in hrows] == [f"H{i:02d}" for i in range(1, 50)] and set(hkey) == {r["item_id"] for r in hrows},
       "49 rows H01-H49, each in the human-review key")
    ok({v["ai_review_id"] for v in hkey.values()} == set(scores), "human key maps one-to-one onto the 49 AI-scored items")
    hby, hd = defaultdict(list), defaultdict(list)
    for r in hrows:
        m = key[hkey[r["item_id"]]["ai_review_id"]]["method"]
        ok(m == hkey[r["item_id"]]["method"], f"{r['item_id']}: human key and AI key agree on the method")
        vals = [r["grounding_0_2"], r["correctness_0_2"], r["clarity_0_2"]] + ([] if r["question_type"] == "short" else [r["distractors_0_2"]])
        ok(all(v in {"0", "1", "2"} for v in vals) and (r["question_type"] == "mcq" or r["distractors_0_2"] == "n/a")
           and r["justification"].strip() != "", f"{r['item_id']}: valid scores and a justification")
        nums = [int(v) for v in vals if v in {"0", "1", "2"}]
        hby[m].append(sum(nums) / (2 * len(nums)) * 8)
        if r["question_type"] == "mcq":
            hd[m].append(int(r["distractors_0_2"]))
    for m, want, pct, d in (("template", "6.52", 81, "0.33"), ("direct_full_context", "7.75", 97, "1.58"), ("studymate_retrieval", "7.70", 96, "1.50")):
        got = sum(hby[m]) / len(hby[m])
        ok(f"{got:.2f}" == want and round(100 * got / 8) == pct, f"{m}: human mean {got:.3f}/8 = {100 * got / 8:.1f}% (reported {want}, {pct}%)")
        dm = sum(hd[m]) / len(hd[m])
        ok(f"{dm:.2f}" == d, f"{m}: human distractor mean {dm:.3f} (reported {d})")
    for literal in ["6.52 (81%)", "7.75 (97%)", "7.70 (96%)", "0.33 (n=6)", "1.50 (n=12)", "41 of 49", "| +0.33 | 0.00 | −0.10 |",
                    "45/49", "26/30", "97% and 96%", "| 81% | 97% | 96% |"]:
        ok(literal in doc, f"RESULTS.md states `{literal}`")

    lines += ["", f"**Result: {'ALL CHECKS PASSED' if not problems else f'{len(problems)} PROBLEM(S)'}**"]
    (RES / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
