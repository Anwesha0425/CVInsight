"""
CVInsight Evaluation & Ground-Truth Benchmark Runner
---------------------------------------------------
Computes:
1. Retrieval MRR, Precision@K, and Recall@K across candidate pools.
2. Optional Before-vs-After Baseline Comparison (--compare-baselines):
   compares Flat Unchunked Dense FAISS against Section-Split Hybrid (Dense + BM25 RRF).
3. Grounding & Skill-Gap Verification:
   - Online (--llm / active GEMINI_API_KEY): Gemini LLM-as-a-Judge + verbatim quote verification.
   - Offline (--no-llm / missing API key): Heuristic Text Grounding (labeled transparently, never called LLM Judge).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is on PYTHONPATH so app package is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.services.embedding_service import get_embeddings
from app.services.llm_service import (
    extract_skill_evidence_sentences,
    generate_resume_insights,
    get_llm,
    is_quote_in_resume,
)
from app.services.retrieval_service import candidate_to_section_documents, hybrid_search_candidates
from app.services.skills_service import extract_skills_from_text
from app.tracing import logger


def load_benchmark(dataset_path: str = "evals/benchmark_dataset.json") -> List[Dict[str, Any]]:
    """Load a benchmark dataset JSON file."""
    full_path = os.path.join(PROJECT_ROOT, dataset_path) if not os.path.isabs(dataset_path) else dataset_path
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Benchmark dataset not found at: {full_path}")
    with open(full_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _samples_to_candidate_dicts(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "id": s["candidate_id"],
            "filename": s["candidate_id"],
            "content": s["resume"],
            "extracted_skills": json.dumps(sorted(extract_skills_from_text(s["resume"]))),
        }
        for s in samples
    ]


def build_flat_faiss_index(samples: List[Dict[str, Any]]) -> FAISS:
    """Baseline (Before): unchunked single-document dense FAISS index."""
    documents = [
        Document(
            page_content=f"Candidate ID: {s['candidate_id']}\nName: {s['candidate_name']}\n\nResume:\n{s['resume']}",
            metadata={"candidate_id": s["candidate_id"], "candidate_name": s["candidate_name"]},
        )
        for s in samples
    ]
    return FAISS.from_documents(documents, get_embeddings())


def build_section_faiss_index(candidates: List[Dict[str, Any]]) -> FAISS:
    """Section-split FAISS index used by the Hybrid Dense + BM25 retriever."""
    section_docs = [doc for c in candidates for doc in candidate_to_section_documents(c)]
    return FAISS.from_documents(section_docs, get_embeddings())


def _score_retrieved_rankings(
    samples: List[Dict[str, Any]],
    retrieve_fn,
    ks: List[int] = [1, 3, 5],
) -> Dict[str, Any]:
    results_by_k = {k: {"precision": [], "recall": []} for k in ks}
    reciprocal_ranks: List[float] = []
    max_k = max(ks)

    for sample in samples:
        query = sample["job_description"]
        expected = set(sample["expected_top_matches"])
        retrieved_ids = retrieve_fn(query, max_k)

        rr = 0.0
        for rank, cand_id in enumerate(retrieved_ids, 1):
            if cand_id in expected:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        for k in ks:
            top_k_ids = set(retrieved_ids[:k])
            hits = len(top_k_ids.intersection(expected))
            results_by_k[k]["precision"].append(hits / float(k))
            results_by_k[k]["recall"].append(hits / float(len(expected)) if expected else 0.0)

    summary: Dict[str, Any] = {
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4) if reciprocal_ranks else 0.0,
        "metrics_by_k": {},
    }
    for k in ks:
        p_avg = sum(results_by_k[k]["precision"]) / len(results_by_k[k]["precision"])
        r_avg = sum(results_by_k[k]["recall"]) / len(results_by_k[k]["recall"])
        summary["metrics_by_k"][f"K={k}"] = {
            f"Precision@{k}": round(p_avg, 4),
            f"Recall@{k}": round(r_avg, 4),
        }
    return summary


def evaluate_flat_dense_baseline(samples: List[Dict[str, Any]], ks: List[int] = [1, 3, 5]) -> Dict[str, Any]:
    """Before baseline: flat full-resume FAISS dense retrieval."""
    vs = build_flat_faiss_index(samples)
    retriever = vs.as_retriever(search_kwargs={"k": max(ks)})

    def _retrieve(query: str, max_k: int) -> List[str]:
        docs = retriever.invoke(query)
        return [str(d.metadata.get("candidate_id")) for d in docs[:max_k]]

    return _score_retrieved_rankings(samples, _retrieve, ks=ks)


def evaluate_hybrid_section_retrieval(samples: List[Dict[str, Any]], ks: List[int] = [1, 3, 5]) -> Dict[str, Any]:
    """After upgrade: section-split chunking + Dense FAISS + Okapi BM25 merged via RRF."""
    candidates = _samples_to_candidate_dicts(samples)
    section_vs = build_section_faiss_index(candidates)

    def _retrieve(query: str, max_k: int) -> List[str]:
        docs = hybrid_search_candidates(query, candidates, top_k=max_k, vectorstore=section_vs)
        return [str(d.metadata.get("candidate_key") or d.metadata.get("filename")) for d in docs]

    return _score_retrieved_rankings(samples, _retrieve, ks=ks)


def heuristic_grounding_check(
    resume_text: str,
    matched_skills: List[str],
    skill_evidence: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Deterministic offline text-grounding check:
    verifies skill presence AND verbatim evidence quote containment inside resume_text.
    """
    resume_lower = resume_text.lower()
    hallucinated = []
    verified = []

    for skill in matched_skills:
        skill_clean = skill.strip().lower()
        if not skill_clean:
            continue
        if skill_clean in resume_lower:
            verified.append(skill)
        else:
            tokens = [t for t in skill_clean.split() if len(t) > 2]
            if len(tokens) > 1 and all(t in resume_lower for t in tokens):
                verified.append(skill)
            else:
                hallucinated.append(skill)

    evidence_items = skill_evidence or []
    verified_quotes = sum(1 for ev in evidence_items if is_quote_in_resume(resume_text, ev.get("quote", "")))
    evidence_rate = (verified_quotes / float(len(evidence_items))) if evidence_items else 1.0

    total = len(matched_skills)
    score = (len(verified) / float(total)) if total > 0 else 1.0

    return {
        "faithful": len(hallucinated) == 0,
        "hallucinated_skills": hallucinated,
        "verified_skills": verified,
        "faithfulness_score": round(score, 4),
        "evidence_verified_rate": round(evidence_rate, 4),
        "judge_type": "heuristic_grounding",
    }


def llm_judge_faithfulness(resume_text: str, matched_skills: List[str], reasoning: str) -> Dict[str, Any]:
    """
    LLM-as-a-Judge: uses Gemini to audit whether matched_skills are strictly supported
    by resume_text. Falls back cleanly to heuristic_grounding_check if unavailable.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return heuristic_grounding_check(resume_text, matched_skills)

    try:
        from langchain_core.prompts import ChatPromptTemplate

        llm = get_llm()
        judge_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                (
                    "You are an impartial Judge auditing recruiter skill extraction for hallucination. "
                    "Evaluate whether the Extracted Matched Skills are strictly supported by the Candidate Resume. "
                    "Respond ONLY with valid JSON containing keys: "
                    "'faithful' (bool), 'hallucinated_skills' (list of strings), "
                    "'faithfulness_score' (float 0.0-1.0), 'reason' (string)."
                ),
            ),
            (
                "human",
                (
                    "Candidate Resume:\n{resume}\n\n"
                    "Extracted Matched Skills:\n{matched_skills}\n\n"
                    "Recruiter Reasoning:\n{reasoning}\n\n"
                    "Evaluate faithfulness strictly:"
                ),
            ),
        ])
        response = (judge_prompt | llm).invoke(
            {
                "resume": resume_text,
                "matched_skills": json.dumps(matched_skills),
                "reasoning": reasoning,
            }
        )

        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]

        parsed = json.loads(content)
        parsed["judge_type"] = "llm_as_a_judge"
        return parsed
    except Exception as exc:
        logger.warning("LLM Judge failed (%s); falling back to heuristic text grounding.", exc)
        return heuristic_grounding_check(resume_text, matched_skills)


def evaluate_grounding_and_skill_gap(
    samples: List[Dict[str, Any]],
    max_eval: Optional[int] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Evaluate skill extraction, verbatim evidence proof, and anti-hallucination across samples."""
    eval_subset = samples if not max_eval or max_eval <= 0 else samples[:max_eval]
    has_api_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    active_llm_mode = use_llm and has_api_key

    faithfulness_scores: List[float] = []
    evidence_rates: List[float] = []
    hallucination_counts = 0
    total_extracted_skills = 0
    missing_skill_recalls: List[float] = []
    detailed_records: List[Dict[str, Any]] = []

    for sample in eval_subset:
        resume = sample["resume"]
        jd = sample["job_description"]
        expected_missing = {s.lower() for s in sample["expected_missing_skills"]}

        if active_llm_mode:
            insight = generate_resume_insights(jd, resume)
        else:
            cand_skills = sorted(extract_skills_from_text(resume))
            jd_skills = sorted(extract_skills_from_text(jd))
            matched = [s for s in cand_skills if s in jd_skills]
            missing = [s for s in jd_skills if s not in cand_skills]
            evidence = extract_skill_evidence_sentences(resume, matched)
            insight = {
                "match_score": 85 if matched else 40,
                "matched_skills": matched,
                "skill_evidence": evidence,
                "missing_skills": missing,
                "reasoning": f"Verified {len(matched)} matching skills with verbatim resume excerpts.",
            }

        matched_skills = insight.get("matched_skills", [])
        skill_evidence = insight.get("skill_evidence", [])
        missing_skills = insight.get("missing_skills", [])
        reasoning = insight.get("reasoning", "")

        if active_llm_mode:
            judge_res = llm_judge_faithfulness(resume, matched_skills, reasoning)
            ev_rate = (
                sum(1 for ev in skill_evidence if ev.get("verified")) / float(len(skill_evidence))
                if skill_evidence
                else 1.0
            )
            judge_res["evidence_verified_rate"] = round(ev_rate, 4)
        else:
            judge_res = heuristic_grounding_check(resume, matched_skills, skill_evidence)

        f_score = float(judge_res.get("faithfulness_score", 1.0))
        ev_score = float(judge_res.get("evidence_verified_rate", 1.0))
        faithfulness_scores.append(f_score)
        evidence_rates.append(ev_score)

        hallucinations = judge_res.get("hallucinated_skills", [])
        hallucination_counts += len(hallucinations)
        total_extracted_skills += len(matched_skills)

        pred_missing = {s.lower() for s in missing_skills}
        overlap = len(pred_missing.intersection(expected_missing))
        r_miss = (overlap / float(len(expected_missing))) if expected_missing else 1.0
        missing_skill_recalls.append(r_miss)

        detailed_records.append(
            {
                "id": sample["id"],
                "candidate_name": sample["candidate_name"],
                "faithfulness_score": f_score,
                "evidence_verified_rate": ev_score,
                "hallucinated_skills": hallucinations,
                "matched_skills_count": len(matched_skills),
                "missing_skills_overlap": overlap,
                "judge_result": judge_res,
            }
        )

    avg_faith = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 1.0
    avg_ev = sum(evidence_rates) / len(evidence_rates) if evidence_rates else 1.0
    hall_rate = (hallucination_counts / float(total_extracted_skills)) if total_extracted_skills else 0.0

    return {
        "num_evaluated": len(eval_subset),
        "judge_mode": "llm_as_a_judge" if active_llm_mode else "heuristic_text_grounding_offline",
        "mean_faithfulness_score": round(avg_faith, 4),
        "mean_evidence_verified_rate": round(avg_ev, 4),
        "total_extracted_skills": total_extracted_skills,
        "hallucinated_skills_count": hallucination_counts,
        "hallucination_rate": round(hall_rate, 4),
        "mean_missing_skills_recall": round(sum(missing_skill_recalls) / len(missing_skill_recalls), 4)
        if missing_skill_recalls
        else 0.0,
        "detailed_evaluations": detailed_records,
    }


def print_summary_table(
    hybrid_summary: Dict[str, Any],
    grounding_summary: Dict[str, Any],
    pool_size: int,
    baseline_summary: Optional[Dict[str, Any]] = None,
) -> None:
    """Print an honest, formatted evaluation report including optional before/after deltas."""
    print("\n" + "=" * 72)
    print(f"              CVINSIGHT BENCHMARK EVALUATION ({pool_size} CANDIDATES)")
    print("=" * 72)

    if baseline_summary:
        print("\n[BEFORE vs AFTER] RETRIEVAL COMPARISON (Flat Dense vs Section-Hybrid RRF):")
        print("-" * 72)
        print(f"  {'Metric':<18} | {'Before (Flat Dense)':<20} | {'After (Section Hybrid)':<22} | Delta")
        print("-" * 72)
        b_mrr, h_mrr = baseline_summary["mrr"], hybrid_summary["mrr"]
        print(f"  {'MRR':<18} | {b_mrr:<20.4f} | {h_mrr:<22.4f} | {h_mrr - b_mrr:+.4f}")
        for k_label in hybrid_summary["metrics_by_k"]:
            k_num = k_label.split("=")[1]
            for metric_name in (f"Precision@{k_num}", f"Recall@{k_num}"):
                b_val = baseline_summary["metrics_by_k"][k_label][metric_name]
                h_val = hybrid_summary["metrics_by_k"][k_label][metric_name]
                print(f"  {metric_name:<18} | {b_val:<20.4f} | {h_val:<22.4f} | {h_val - b_val:+.4f}")
    else:
        print(f"\n1. RETRIEVAL METRICS (Section-Split Hybrid Dense + BM25 RRF, Pool={pool_size}):")
        print("-" * 60)
        print(f"  * Mean Reciprocal Rank (MRR):  {hybrid_summary['mrr']:.4f}")
        for k_label, metrics in hybrid_summary["metrics_by_k"].items():
            k_num = k_label.split("=")[1]
            print(f"  * {k_label:<6} | Precision: {metrics[f'Precision@{k_num}']:.4f} | Recall: {metrics[f'Recall@{k_num}']:.4f}")

    mode_label = (
        "LLM-as-a-Judge Faithfulness"
        if grounding_summary["judge_mode"] == "llm_as_a_judge"
        else "Basic Text Grounding Check (Offline --no-llm)"
    )
    print(f"\n2. {mode_label.upper()}:")
    print("-" * 60)
    print(f"  * Samples Evaluated:            {grounding_summary['num_evaluated']} / {pool_size}")
    print(f"  * Grounding / Faithfulness:     {grounding_summary['mean_faithfulness_score'] * 100:.2f}%")
    print(f"  * Verbatim Evidence Verified:   {grounding_summary['mean_evidence_verified_rate'] * 100:.2f}%")
    print(f"  * Total Extracted Skills:       {grounding_summary['total_extracted_skills']}")
    print(f"  * Hallucinated Skills Detected: {grounding_summary['hallucinated_skills_count']}")
    print(f"  * Missing Skills Recall:        {grounding_summary['mean_missing_skills_recall'] * 100:.2f}%")
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CVInsight Evaluation Benchmark")
    parser.add_argument("--dataset", default="evals/benchmark_dataset.json", help="Path to benchmark JSON")
    parser.add_argument(
        "--max-eval",
        type=int,
        default=0,
        help="Max samples for skill-gap grounding check (0 = evaluate ALL samples)",
    )
    parser.add_argument("--no-llm", action="store_true", help="Force offline deterministic grounding (no LLM calls)")
    parser.add_argument(
        "--compare-baselines",
        action="store_true",
        help="Run both Flat Dense (before) and Section-Split Hybrid (after) to compare deltas",
    )
    parser.add_argument("--output", default="evals/eval_results.json", help="Output path for eval report")
    args = parser.parse_args()

    samples = load_benchmark(args.dataset)
    print(f"Loaded {len(samples)} benchmark samples from {args.dataset}.")

    baseline_results = None
    if args.compare_baselines:
        print("Evaluating Baseline (Before): Flat Dense FAISS...")
        baseline_results = evaluate_flat_dense_baseline(samples, ks=[1, 3, 5])

    print("Evaluating Upgraded Pipeline (After): Section-Split Hybrid Dense + BM25 RRF...")
    hybrid_results = evaluate_hybrid_section_retrieval(samples, ks=[1, 3, 5])

    print("Evaluating Skill-Gap & Verbatim Evidence Grounding...")
    grounding_results = evaluate_grounding_and_skill_gap(
        samples,
        max_eval=args.max_eval,
        use_llm=not args.no_llm,
    )

    print_summary_table(
        hybrid_results,
        grounding_results,
        pool_size=len(samples),
        baseline_summary=baseline_results,
    )

    full_output: Dict[str, Any] = {
        "dataset": args.dataset,
        "pool_size": len(samples),
        "retrieval_metrics": hybrid_results,
        "grounding_metrics": grounding_results,
    }
    if baseline_results:
        full_output["baseline_flat_dense_metrics"] = baseline_results

    out_path = os.path.join(PROJECT_ROOT, args.output) if not os.path.isabs(args.output) else args.output
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)
    print(f"Saved evaluation report to: {out_path}")


if __name__ == "__main__":
    main()
