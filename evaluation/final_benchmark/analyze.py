"""Build comparison tables from a raw benchmark run (+ optional blinded quality scores).

    .venv\\Scripts\\python -m evaluation.final_benchmark.analyze                # latest raw file
    .venv\\Scripts\\python -m evaluation.final_benchmark.analyze --sample       # (re)build the blinded review sheet

Outputs (results/): tables_<stamp>.md, summary_<stamp>.json; review/: blinded_review.md, review_key.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES, REV = HERE / "results", HERE / "review"
METHODS = ["template", "direct_full_context", "studymate_retrieval"]
LABEL = {"template": "Template (offline cloze)", "direct_full_context": "Direct full-context LLM",
         "studymate_retrieval": "StudyMate retrieval-grounded"}


PROVIDER_ERRORS = ("LLMUnavailableError", "LLMRateLimitError", "LLMTimeoutError", "LLMTransientError")


def provider_outage(r) -> bool:
    """Run lost because the provider did not answer (HTTP 5xx/429/timeout), not because of the method."""
    return r["status"] == "FAILED" and any(e in (r.get("error") or "") for e in PROVIDER_ERRORS)


def load(stamp: str | None):
    """One batch (--stamp) or, by default, every batch in results/ combined (each row tagged with its batch)."""
    raws = [RES / f"raw_{stamp}.jsonl"] if stamp else sorted(RES.glob("raw_*.jsonl"))
    rows, metas = [], []
    for raw in raws:
        s = raw.stem.removeprefix("raw_")
        metas.append(json.loads((RES / f"meta_{s}.json").read_text(encoding="utf-8")))
        rows += [{**json.loads(line), "batch": s} for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = dict(metas[-1]); meta["batches"] = [m["timestamp_utc"] for m in metas]
    return "+".join(meta["batches"]) if len(metas) > 1 else metas[0]["timestamp_utc"], meta, rows


def pct(n, d):
    return f"{100 * n / d:.0f}% ({n}/{d})" if d else "n/a"


def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def summarize(rows, meta, lecture=None):
    price = meta["price_usd_per_million"]
    out = {}
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m and (lecture is None or r["lecture"] == lecture)]
        if not rs:
            continue
        produced = [r for r in rs if r.get("checks")]
        valid = [r for r in produced if r["checks"]["quiz_valid"]]
        qs = [c for r in produced for c in r["checks"]["per_question"]]
        lat = [r["latency_s"] for r in rs if r["status"] == "OK" or (m == "template" and r.get("checks"))]
        cost = [(r["in_tok"] * price["input"] + r["out_tok"] * price["output"]) / 1e6 for r in rs]
        llm = m != "template"
        answered = [r for r in rs if not provider_outage(r)]
        ok = [r for r in rs if r["status"] == "OK"]
        # Lecture text only (no system prompt): StudyMate = selected passages block; direct = whole extracted lecture.
        sent = [r["context_chars"] if m == "studymate_retrieval" else
                (meta["lectures"][r["lecture"]]["full_lecture_chars"] if m == "direct_full_context" else 0)
                for r in ok if m != "studymate_retrieval" or r.get("context_chars") is not None]
        out[m] = {
            "runs": len(rs),
            "provider_outages": len(rs) - len(answered),
            "valid_quiz_when_provider_answered": (sum(1 for r in answered if r.get("checks") and r["checks"]["quiz_valid"]), len(answered)),
            "runs_failed_no_quiz": sum(1 for r in rs if not r.get("checks")),
            "failure_reasons": sorted({(r.get("error") or "")[:110] for r in rs if not r.get("checks")} - {""}),
            "valid_quiz": (len(valid), len(rs)),
            "plan_followed": (sum(r["checks"]["topic_type_plan_followed"] for r in produced), len(rs)),
            "questions": len(qs),
            "q_structural": (sum(c["structurally_valid"] for c in qs), len(qs)),
            "q_evidence_verbatim": (sum(c["evidence_verbatim_in_lecture"] for c in qs), len(qs)),
            "q_evidence_on_page": (sum(c["evidence_on_cited_page"] for c in qs), len(qs)),
            "q_answer_supported": (sum(c["answer_supported_by_evidence"] for c in qs), len(qs)),
            "first_attempt_success": (sum(1 for r in rs if r["status"] == "OK" and r.get("http_attempts", 0) <= 1), len(rs)) if llm else None,
            "http_attempts_total": sum(r.get("http_attempts", 0) for r in rs),
            "transport_errors": sum(1 for r in rs for a in r.get("attempt_log", []) if not a.get("ok")),
            "latency_mean_s": st.mean(lat) if lat else None, "latency_median_s": st.median(lat) if lat else None,
            "latency_max_s": max(lat) if lat else None,
            # Per successful quiz (failed runs report 0 tokens and would deflate the mean).
            "in_tok_mean": st.mean([r["in_tok"] for r in ok]) if ok else 0, "out_tok_mean": st.mean([r["out_tok"] for r in ok]) if ok else 0,
            "cost_mean_usd": st.mean([c for r, c in zip(rs, cost) if r["status"] == "OK"]) if ok else 0.0,
            "cost_total_usd": sum(cost),
            "chars_sent_mean": st.mean(sent) if sent else 0,
        }
    return out


def table(s, meta, title, lecture=None):
    full = None if lecture is None else meta["lectures"][lecture]["full_lecture_chars"]
    L = [f"### {title}", "", "| Metric (automated) | " + " | ".join(LABEL[m] for m in s) + " |",
         "|---|" + "---:|" * len(s)]
    def row(name, fn):
        L.append(f"| {name} | " + " | ".join(fn(v) for v in s.values()) + " |")
    row("Runs", lambda v: str(v["runs"]))
    row("Runs with no quiz returned", lambda v: str(v["runs_failed_no_quiz"]))
    row("— of which provider outages (HTTP 503/429/timeout after retry)", lambda v: str(v["provider_outages"]))
    row("Valid quiz output, all runs", lambda v: pct(*v["valid_quiz"]))
    row("**Valid quiz output, runs where the provider answered** (5 q, 3 MCQ + 2 short, well-formed)",
        lambda v: pct(*v["valid_quiz_when_provider_answered"]))
    row("Followed the topic/type plan exactly", lambda v: pct(*v["plan_followed"]))
    row("Questions produced", lambda v: str(v["questions"]))
    row("Question structurally valid", lambda v: pct(*v["q_structural"]))
    row("**Evidence quote found verbatim in lecture**", lambda v: pct(*v["q_evidence_verbatim"]))
    row("Evidence found on the cited page", lambda v: pct(*v["q_evidence_on_page"]))
    row("**Answer supported by its evidence** (lexical check)", lambda v: pct(*v["q_answer_supported"]))
    row("First-attempt success (no retry)", lambda v: "n/a (offline)" if v["first_attempt_success"] is None else pct(*v["first_attempt_success"]))
    row("Total HTTP attempts (incl. retries)", lambda v: str(v["http_attempts_total"]))
    row("Transport errors (429/503 etc.)", lambda v: str(v["transport_errors"]))
    row("**Generation latency**, mean / median / max (s)",
        lambda v: f"{fmt(v['latency_mean_s'], 3 if v['latency_mean_s'] and v['latency_mean_s'] < 0.1 else 2)} / "
                  f"{fmt(v['latency_median_s'], 3 if v['latency_median_s'] and v['latency_median_s'] < 0.1 else 2)} / "
                  f"{fmt(v['latency_max_s'], 3 if v['latency_max_s'] and v['latency_max_s'] < 0.1 else 2)}")
    row("Input / output tokens per successful quiz (mean, incl. retries)", lambda v: f"{v['in_tok_mean']:.0f} / {v['out_tok_mean']:.0f}")
    row("**Est. API cost per successful quiz** (USD)", lambda v: f"${v['cost_mean_usd']:.5f}")
    row("Est. total spend for all runs (USD)", lambda v: f"${v['cost_total_usd']:.4f}")
    row("Lecture characters sent to provider per successful quiz (mean)",
        lambda v: f"{v['chars_sent_mean']:.0f}" + (f" ({100 * v['chars_sent_mean'] / full:.0f}% of lecture)" if full and v["chars_sent_mean"] else ""))
    return "\n".join(L) + "\n"


def build_sample(rows, runs_per_method=2, seed=20261204):
    """Blinded sheet: template run 1 + first N successful runs of each LLM method, per lecture, shuffled."""
    items = []
    for lec in ("ethics", "pm"):
        for m in METHODS:
            rs = [r for r in rows if r["method"] == m and r["lecture"] == lec and r.get("questions") and r["status"] == "OK"]
            rs = rs[:1] if m == "template" else rs[:runs_per_method]
            for r in rs:
                for q in r["questions"]:
                    items.append({"method": m, "lecture": lec, "run": f"{r['batch']}/{r['run']}", "q": q})
    random.Random(seed).shuffle(items)
    REV.mkdir(exist_ok=True)
    key, md = {}, ["# Blinded question-quality review sheet", "",
                   "Method labels are hidden. Score each item 0/1/2 on Grounding, Correctness, Clarity, Distractors "
                   "(`evaluation/quality_rubric.md`). Short-answer items have no distractors: Distractors = n/a and the "
                   "score is normalised to /6 → /8. Source text = the lecture page(s) the item cites (verified by the reviewer "
                   "against the full extracted lecture when the cited page is wrong).", ""]
    for i, it in enumerate(items, 1):
        rid = f"R{i:02d}"; q = it["q"]
        key[rid] = {"method": it["method"], "lecture": it["lecture"], "run": it["run"], "question_id": q.get("question_id")}
        md += [f"## {rid} — lecture: {it['lecture']} — {q.get('question_type')} — topic: {q.get('topic')}",
               f"**Q:** {q.get('question')}", ""]
        if q.get("options"):
            md += [f"**Options:** " + " | ".join(str(o) for o in q["options"])]
        md += [f"**Marked answer:** {q.get('correct_answer')}", f"**Answer evidence:** {q.get('answer_evidence')}",
               f"**Cited page(s):** {q.get('pages')}", ""]
    (REV / "blinded_review.md").write_text("\n".join(md), encoding="utf-8")
    (REV / "review_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    return len(items)


def quality(rows_key_path=REV / "review_key.json", scores_path=REV / "quality_scores.json"):
    if not scores_path.exists() or not rows_key_path.exists():  # withheld until the human review is complete
        return None
    key = json.loads(rows_key_path.read_text(encoding="utf-8"))
    scores = json.loads(scores_path.read_text(encoding="utf-8"))["scores"]
    agg = {}
    for rid, sc in scores.items():
        m = key[rid]["method"]
        crit = [sc["grounding"], sc["correctness"], sc["clarity"]] + ([sc["distractors"]] if sc.get("distractors") is not None else [])
        norm8 = sum(crit) / (2 * len(crit)) * 8
        a = agg.setdefault(m, {"n": 0, "sum8": [], "g": [], "c": [], "cl": [], "d": [], "by_lecture": {}})
        a["n"] += 1; a["sum8"].append(norm8); a["g"].append(sc["grounding"]); a["c"].append(sc["correctness"]); a["cl"].append(sc["clarity"])
        if sc.get("distractors") is not None:
            a["d"].append(sc["distractors"])
        a["by_lecture"].setdefault(key[rid]["lecture"], []).append(norm8)
    return agg


def quality_table(agg):
    L = ["### Earlier AI-assisted quality assessment (8-point rubric; single AI scorer; superseded by the blinded human review in `human_review_results.md`) — NOT an automated measurement", "",
         "| Rubric (mean, 0–2 each) | " + " | ".join(LABEL[m] for m in METHODS if m in agg) + " |", "|---|" + "---:|" * len(agg)]
    ms = [m for m in METHODS if m in agg]
    def row(name, fn):
        L.append(f"| {name} | " + " | ".join(fn(agg[m]) for m in ms) + " |")
    row("Items scored", lambda a: str(a["n"]))
    row("Grounding", lambda a: f"{st.mean(a['g']):.2f}")
    row("Correctness", lambda a: f"{st.mean(a['c']):.2f}")
    row("Clarity", lambda a: f"{st.mean(a['cl']):.2f}")
    row("Distractors (MCQ only)", lambda a: f"{st.mean(a['d']):.2f} (n={len(a['d'])})" if a["d"] else "n/a")
    row("**Question quality /8** (short answers normalised)", lambda a: f"**{st.mean(a['sum8']):.2f}** ({100 * st.mean(a['sum8']) / 8:.0f}%)")
    row("— Ethics /8", lambda a: f"{st.mean(a['by_lecture'].get('ethics', [0])):.2f}" if a["by_lecture"].get("ethics") else "n/a")
    row("— Project Management /8", lambda a: f"{st.mean(a['by_lecture'].get('pm', [0])):.2f}" if a["by_lecture"].get("pm") else "n/a")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp"); ap.add_argument("--sample", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    stamp, meta, rows = load(a.stamp)
    if a.sample:
        if (REV / "quality_scores.json").exists() and not a.force:
            raise SystemExit("review/quality_scores.json exists: rebuilding the sheet would reshuffle IDs. Use --force deliberately.")
        print("blinded items:", build_sample(rows)); return
    parts = [f"# Final benchmark tables — run {stamp}", "",
             f"Commit `{meta['commit']}` · {meta['provider']} `{meta['model']}` · temperature {meta['temperature_default']} · "
             f"validation retries {meta['validation_retries']} · prices ${meta['price_usd_per_million']['input']}/"
             f"${meta['price_usd_per_million']['output']} per 1M in/out tokens", ""]
    summary = {"stamp": stamp, "meta": meta, "overall": summarize(rows, meta)}
    parts.append(table(summary["overall"], meta, "Both lectures combined"))
    for lec, name in (("ethics", "Ethics lecture"), ("pm", "Project Management lecture")):
        summary[lec] = summarize(rows, meta, lec)
        parts.append(table(summary[lec], meta, name, lec))
    agg = quality()
    if agg:
        parts.append(quality_table(agg))
        summary["quality"] = {m: {"n": v["n"], "mean_8": st.mean(v["sum8"])} for m, v in agg.items()}
    fails = [r for r in rows if r["status"] != "OK" or (r.get("checks") and not r["checks"]["quiz_valid"])]
    parts += ["### Every non-OK or invalid run", "", "| Method | Lecture | Batch/run | Status | Attempts | Detail |", "|---|---|---:|---|---:|---|"]
    for r in fails:
        detail = r.get("error") or "; ".join(f"{f['topic'][:30]}: {f['reason']}" for f in r.get("failures", [])) or \
                 ("invalid structure" if r.get("checks") and not r["checks"]["quiz_valid"] else "")
        parts.append(f"| {r['method']} | {r['lecture']} | {r['batch'][9:15]}/{r['run']} | {r['status']} | {r.get('http_attempts', 0)} | "
                     f"{detail[:120]} {' '.join(r.get('validator_codes') or [])} |")
    retried = [r for r in rows if r.get("http_attempts", 0) > 1]
    parts += ["", "### Runs that needed more than one HTTP attempt", "", "| Method | Lecture | Batch/run | Status | Attempts | Attempt log |", "|---|---|---:|---|---:|---|"]
    for r in retried:
        log = ", ".join(f"{a['secs']}s{'' if a.get('ok') else ' ' + a.get('error', '')[:40]}" for a in r["attempt_log"])
        parts.append(f"| {r['method']} | {r['lecture']} | {r['batch'][9:15]}/{r['run']} | {r['status']} | {r['http_attempts']} | {log} |")
    (RES / f"tables_{stamp}.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    (RES / f"summary_{stamp}.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
