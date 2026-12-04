"""Final comparative benchmark: template vs direct full-context LLM vs StudyMate retrieval-grounded LLM.

Run from the repository root (see README.md in this folder):

    .venv\\Scripts\\python -m evaluation.final_benchmark.run_final_benchmark --runs 5 --pause 20

Writes ONLY into evaluation/final_benchmark/results/ (never touches other evaluation files).
Reads the API configuration from the project's .env through src.config; never prints secrets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from src.config import load_settings
from src.llm_service import LLMService
from src.personalization import PersonalizationEngine, StudentProfile
from src.prompts import lecture_topics
from src.quiz_generator import _allocate_short_answers
from src.schemas import LLMRequest
from ui.lecture import read_lecture, select_passages
from ui.study import new_practice

from . import template_generator

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PRICE_IN, PRICE_OUT = 0.30, 2.50  # USD / 1M tokens, gemini-3.5-flash-lite standard paid tier (ai.google.dev/gemini-api/docs/pricing)
LECTURES = {
    "ethics": Path.home() / "Downloads" / "2_Ethical principles and standards used in engineering practices (1).pdf",
    "pm": Path.home() / "Downloads" / "3_Project management, risk management, change management and applications in business life.pdf",
}
DIRECT_SYSTEM = """You are a university tutor writing a study quiz from a lecture.
Use only the lecture text provided by the user. Do not use outside knowledge.
Return one JSON object and nothing else, with this shape:
{"questions": [{"question_id": "q1", "topic": "<planned topic>", "question_type": "mcq" or "short",
  "question": "<question text>", "options": ["<4 options for mcq, [] for short>"],
  "correct_answer": "<for mcq: exactly one of the options>", "page": <page number of the supporting text>,
  "answer_evidence": "<verbatim quote from the lecture that supports the correct answer>"}]}
Follow the requested topics, question types and difficulty exactly."""

_STOP = set("the a an of and or to in on for with by is are be as at that this from its it their they which what who "
            "how why when does do according lecture".split())


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[•▪]", " ", text)
    return " ".join(re.sub(r"[^\w\s%'.,:;()/-]", " ", text.lower()).split())


def evidence_parts(evidence: str) -> list[str]:
    return [p.strip(" .,;:") for p in re.split(r"\.\.\.|…", norm(evidence)) if len(p.strip(" .,;:")) >= 3]


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", norm(text)) if len(w) >= 3 and w not in _STOP]


def check_question(q: dict, page_text: dict[int, str], full_text: str) -> dict:
    """The same neutral automated checks for every method."""
    qtype = q.get("question_type")
    options = q.get("options") or []
    answer = str(q.get("correct_answer") or "")
    structural = bool(str(q.get("question") or "").strip()) and bool(answer.strip()) and qtype in ("mcq", "short")
    if qtype == "mcq":
        structural &= (len(options) == 4 and len({norm(o) for o in options}) == 4 and all(str(o).strip() for o in options)
                       and answer in options)
    parts = evidence_parts(str(q.get("answer_evidence") or ""))
    pages = [p for p in q.get("pages") or [] if p in page_text]
    in_lecture = bool(parts) and all(p in full_text for p in parts)
    on_page = bool(parts) and bool(pages) and all(any(p in page_text[pg] for pg in pages) for p in parts)
    ev = " ".join(parts)
    words = content_words(answer)
    overlap = (sum(w in ev for w in words) / len(words)) if words else 0.0
    supported = in_lecture and (norm(answer).strip(" .") in ev or overlap >= 0.6)
    return {"structurally_valid": structural, "evidence_verbatim_in_lecture": in_lecture,
            "evidence_on_cited_page": on_page, "answer_supported_by_evidence": supported,
            "answer_evidence_word_overlap": round(overlap, 3)}


def quiz_checks(questions: list[dict], type_plan: dict, page_text, full_text) -> dict:
    per_q = [check_question(q, page_text, full_text) for q in questions]
    counts = {"mcq": sum(q.get("question_type") == "mcq" for q in questions),
              "short": sum(q.get("question_type") == "short" for q in questions)}
    want = {"mcq": sum(v["mcq"] for v in type_plan.values()), "short": sum(v["short"] for v in type_plan.values())}
    planned = sorted((t, k) for t, v in type_plan.items() for k in ("mcq", "short") for _ in range(v[k]))
    got = sorted((q.get("topic"), q.get("question_type")) for q in questions)
    return {"counts": counts, "count_ok": counts == want and len(questions) == sum(want.values()),
            "topic_type_plan_followed": got == planned,
            "quiz_valid": counts == want and len(questions) == sum(want.values()) and all(c["structurally_valid"] for c in per_q),
            "per_question": per_q}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between LLM calls (avoids per-minute rate limits)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = OUT / f"raw_{stamp}.jsonl"

    settings = load_settings()
    svc = LLMService(settings)
    attempts: list[dict] = []
    original = svc._backend.complete

    def counted(*a, **k):
        t0 = time.perf_counter(); rec = {}
        try:
            c = original(*a, **k)
            rec = {"ok": True, "finish": c.finish_reason, "in_tok": c.usage.prompt_tokens, "out_tok": c.usage.completion_tokens}
            return c
        except Exception as exc:  # recorded, then re-raised to the caller
            rec = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
            raise
        finally:
            rec["secs"] = round(time.perf_counter() - t0, 3); attempts.append(rec)
    svc._backend.complete = counted

    meta = {"timestamp_utc": stamp, "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "provider": settings.provider, "model": settings.model, "temperature_default": settings.temperature,
            "validation_retries": settings.validation_retries, "max_retries": settings.max_retries,
            "price_usd_per_million": {"input": PRICE_IN, "output": PRICE_OUT}, "python": platform.python_version(),
            "runs_per_llm_method": args.runs, "pause_s": args.pause, "lectures": {}}
    records = []

    lectures = {}
    for key, path in LECTURES.items():
        data = path.read_bytes()
        t0 = time.perf_counter(); lec = read_lecture(path.name, data); extract_s = time.perf_counter() - t0
        from src.pdf_processor import extract_pdf
        pdf = extract_pdf(data, path.name)
        page_text = {p.number: norm(" ".join(b.text for b in p.blocks)) for p in pdf.pages}
        full_raw = "\n".join(f"[Page {p.number}]\n" + "\n".join(b.text for b in p.blocks) for p in pdf.pages if p.blocks)
        plan = PersonalizationEngine().plan_next_quiz(StudentProfile("benchmark"), available_topics=lecture_topics(lec.chunks))
        short = _allocate_short_answers(plan, min(2, plan.num_questions // 2))
        type_plan = {t: {"mcq": n - short[t], "short": short[t]} for t, n in plan.topic_allocation.items()}
        lectures[key] = dict(lec=lec, page_text=page_text, full_text=norm(" ".join(page_text.values())), full_raw=full_raw,
                             plan=plan, type_plan=type_plan)
        meta["lectures"][key] = {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "pages": lec.pages,
                                 "chunks": len(lec.chunks), "extract_seconds": round(extract_s, 3),
                                 "full_lecture_chars": len(full_raw), "plan": plan.to_dict(), "type_plan": type_plan}

    def emit(rec):
        records.append(rec)
        with raw_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # ---- Method 1: template (offline, deterministic) ----
    for key, L in lectures.items():
        for run in range(1, args.runs + 1):
            t0 = time.perf_counter(); out = template_generator.generate(L["type_plan"], L["lec"].chunks); secs = time.perf_counter() - t0
            qs = [{**q, "pages": [q["page"]]} for q in out["questions"]]
            emit({"method": "template", "lecture": key, "run": run, "status": "OK" if not out["failures"] else "PARTIAL",
                  "failures": out["failures"], "latency_s": round(secs, 6), "http_attempts": 0, "in_tok": 0, "out_tok": 0,
                  "chars_sent_to_provider": 0, "questions": qs, "checks": quiz_checks(qs, L["type_plan"], L["page_text"], L["full_text"])})

    # ---- Methods 2 and 3: alternate per run to balance provider conditions ----
    def direct(key, L, run):
        req_user = (f"Requirements: difficulty {L['plan'].difficulty.value}; exactly "
                    f"{sum(v['mcq'] for v in L['type_plan'].values())} MCQs and {sum(v['short'] for v in L['type_plan'].values())} "
                    f"short-answer questions; one question per topic with this type plan: {json.dumps(L['type_plan'], ensure_ascii=False)}\n\n"
                    f"Full lecture text (page-marked):\n{L['full_raw']}")
        req = LLMRequest(system_prompt=DIRECT_SYSTEM, user_prompt=req_user, response_format="json",
                         temperature=settings.temperature, max_output_tokens=3000)
        a0 = len(attempts); t0 = time.perf_counter(); status, error, qs, parse_ok = "OK", None, [], False
        try:
            resp = svc.generate(req)
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.content.strip())
            try:
                body = json.loads(content); parse_ok = True
                qs = [{**q, "pages": [int(q["page"])] if str(q.get("page", "")).strip().isdigit() else []}
                      for q in body.get("questions", []) if isinstance(q, dict)]
            except (json.JSONDecodeError, AttributeError, TypeError, ValueError) as exc:
                status, error = "INVALID_OUTPUT", f"unparseable JSON: {exc}"[:200]
        except Exception as exc:
            status, error = "FAILED", f"{type(exc).__name__}: {exc}"[:300]
        secs = time.perf_counter() - t0; used = attempts[a0:]
        return {"method": "direct_full_context", "lecture": key, "run": run, "status": status, "error": error,
                "json_parsed": parse_ok, "latency_s": round(secs, 3), "http_attempts": len(used), "attempt_log": used,
                "in_tok": sum(a.get("in_tok", 0) for a in used), "out_tok": sum(a.get("out_tok", 0) for a in used),
                "chars_sent_to_provider": len(DIRECT_SYSTEM) + len(req_user), "questions": qs,
                "checks": quiz_checks(qs, L["type_plan"], L["page_text"], L["full_text"]) if qs else None}

    def studymate(key, L, run):
        a0 = len(attempts); t0 = time.perf_counter(); status, error, qs, ctx_chars = "OK", None, [], None
        codes = []
        try:
            p = new_practice(L["lec"], StudentProfile(f"benchmark-{key}-{run}"), service=svc)
            ctx = p.generated.context; ctx_chars = len(ctx.text)
            by_id = {c.chunk_id: c for c in ctx.included}
            if p.plan.to_dict() != L["plan"].to_dict():
                status = "PLAN_MISMATCH"
            for q in p.generated.questions:
                qs.append({"question_id": q.question_id, "topic": q.topic, "question_type": q.question_type,
                           "question": q.question, "options": list(q.options), "correct_answer": q.correct_answer,
                           "cited_chunks": list(q.cited_chunks), "pages": sorted({by_id[c].page for c in q.cited_chunks if c in by_id}),
                           "answer_evidence": q.answer_evidence, "question_evidence": q.question_evidence})
        except Exception as exc:
            status, error = "FAILED", f"{type(exc).__name__}: {exc}"[:300]
            codes = [f"{i.code}@{i.question_id}" for i in getattr(exc, "issues", ())]
        secs = time.perf_counter() - t0; used = attempts[a0:]
        return {"method": "studymate_retrieval", "lecture": key, "run": run, "status": status, "error": error,
                "validator_codes": codes, "latency_s": round(secs, 3), "http_attempts": len(used), "attempt_log": used,
                "in_tok": sum(a.get("in_tok", 0) for a in used), "out_tok": sum(a.get("out_tok", 0) for a in used),
                "context_chars": ctx_chars, "questions": qs,
                "checks": quiz_checks(qs, L["type_plan"], L["page_text"], L["full_text"]) if qs else None}

    order = 0
    for run in range(1, args.runs + 1):
        for key, L in lectures.items():
            pair = (direct, studymate) if (run + order) % 2 else (studymate, direct)
            order += 1
            for fn in pair:
                rec = fn(key, L, run)
                emit(rec)
                print(f"{rec['method']:20} {key:6} run {run}: {rec['status']:14} {rec['latency_s']:7.2f}s "
                      f"attempts={rec['http_attempts']} tokens={rec['in_tok']}/{rec['out_tok']} "
                      f"{(rec.get('error') or '')[:90]} {rec.get('validator_codes') or ''}", flush=True)
                time.sleep(args.pause)

    meta["raw_file"] = raw_path.name
    (OUT / f"meta_{stamp}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("raw:", raw_path)


if __name__ == "__main__":
    sys.exit(main())
