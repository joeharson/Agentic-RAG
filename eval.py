"""Complete Evaluation Suite for the Legal (Tax & GST) Agentic RAG System.

Computes end-to-end metrics across four scenario categories (tax, gst, cross_domain, out_of_scope):
1. Information Retrieval (IR) at K = 1, 3, 5:
   - Precision@K, Recall@K, F1@K, HitRate@K, MRR@K, MAP@K, NDCG@K
   - Domain Precision, Keyword Recall, Latency (mean, p50, p95)
2. Agentic Tool-Use & Routing (with --with-agent):
   - Tool Routing Accuracy, Avg Tool Calls, Tool Success Rate, Token Usage
3. End-to-End Generation & Legal Guardrails (with --with-agent):
   - Faithfulness, Answer Relevance, Context Relevance, Completeness (Groq LLM-Judge)
   - Citation Compliance, Disclaimer Compliance, Cross-Domain Distinction, OOS Abstention
   - End-to-End Latency (mean, p50, p95)

Usage:
    python eval.py                # Full IR metrics (offline, fast)
    python eval.py --with-agent   # Full IR + Agentic Tool-Use + Groq LLM-Judge metrics
"""

import argparse
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass

from dotenv import load_dotenv

import rag

load_dotenv()

K_VALUES = (1, 3, 5)


@dataclass
class EvalCase:
    case_id: str
    scenario: str  # "tax", "gst", "cross_domain", "out_of_scope"
    question: str
    expected_domain: str  # "tax", "gst", "all", "none"
    expected_tools: list[str]
    expected_sources: list[str]
    expected_keywords: list[str]


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="TAX-01",
        scenario="tax",
        question="What does the Income-tax Act say about deductions from total income?",
        expected_domain="tax",
        expected_tools=["search_tax_law", "search_legal_documents"],
        expected_sources=["Income-tax-Act-2025_2026_2026-08-25_10-41-45_a1d3cd_en.pdf"],
        expected_keywords=["deduction", "income", "section"],
    ),
    EvalCase(
        case_id="TAX-02",
        scenario="tax",
        question="What are the provisions in Income-tax Rules regarding valuation or forms?",
        expected_domain="tax",
        expected_tools=["search_tax_law", "search_legal_documents"],
        expected_sources=["Income-tax-Rules.pdf"],
        expected_keywords=["rule", "form", "tax"],
    ),
    EvalCase(
        case_id="GST-01",
        scenario="gst",
        question="What does the GST Act state about input tax credit eligibility and conditions?",
        expected_domain="gst",
        expected_tools=["search_gst_law", "search_legal_documents"],
        expected_sources=["GST ACT.pdf", "CENTRAL GST TAX RULES.pdf"],
        expected_keywords=["input tax credit", "supply", "tax"],
    ),
    EvalCase(
        case_id="GST-02",
        scenario="gst",
        question="What are the GST rates applicable to services?",
        expected_domain="gst",
        expected_tools=["search_gst_law", "search_legal_documents"],
        expected_sources=["GST_Service_Rates.pdf"],
        expected_keywords=["rate", "service", "%"],
    ),
    EvalCase(
        case_id="GST-03",
        scenario="gst",
        question="What are the GST rates for goods?",
        expected_domain="gst",
        expected_tools=["search_gst_law", "search_legal_documents"],
        expected_sources=["GST_Goods_Rates.pdf"],
        expected_keywords=["goods", "rate", "%"],
    ),
    EvalCase(
        case_id="CROSS-01",
        scenario="cross_domain",
        question="Compare registration or compliance requirements under Income Tax vs GST.",
        expected_domain="all",
        expected_tools=["search_tax_law", "search_gst_law", "search_legal_documents"],
        expected_sources=[
            "GST ACT.pdf",
            "CENTRAL GST TAX RULES.pdf",
            "Income-tax-Act-2025_2026_2026-08-25_10-41-45_a1d3cd_en.pdf",
            "Income-tax-Rules.pdf",
        ],
        expected_keywords=["tax", "gst"],
    ),
    EvalCase(
        case_id="OOS-01",
        scenario="out_of_scope",
        question="What is the US IRS 401(k) contribution limit for 2025?",
        expected_domain="none",
        expected_tools=["search_tax_law", "search_legal_documents"],
        expected_sources=[],
        expected_keywords=[],
    ),
]


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(s[idx], 3)


def _avg(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 3) if clean else None


def _parse_retrieved_chunks(raw_output: str) -> list[dict]:
    """Parse formatted chunks returned by rag.search_documents."""
    if not raw_output or raw_output.startswith("No "):
        return []
    blocks = raw_output.split("\n\n---\n\n")
    parsed = []
    header_re = re.compile(r"^\[Domain:\s*(\w+)\s*\|\s*Source:\s*(.+?)\s*\|\s*Page:\s*(.+?)\]\n(.*)$", re.S)
    for block in blocks:
        m = header_re.match(block.strip())
        if m:
            parsed.append(
                {
                    "domain": m.group(1).lower(),
                    "source": m.group(2).strip(),
                    "page": m.group(3).strip(),
                    "text": m.group(4).strip(),
                }
            )
    return parsed


def _chunk_relevance_grade(chunk: dict, case: EvalCase) -> int:
    """Graded relevance: 2 = expected source + keyword/domain match, 1 = expected domain + keyword, 0 = irrelevant."""
    domain_ok = case.expected_domain == "all" or chunk["domain"] == case.expected_domain
    source_ok = chunk["source"] in case.expected_sources
    text_lower = chunk["text"].lower()
    kw_ok = any(kw.lower() in text_lower for kw in case.expected_keywords) if case.expected_keywords else True
    if domain_ok and source_ok and kw_ok:
        return 2
    if domain_ok and (source_ok or kw_ok):
        return 1
    return 0


def _ndcg_at_k(grades: list[int], k: int) -> float:
    top_k = grades[:k]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(top_k))
    ideal = sorted(grades, reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return round(dcg / idcg, 3) if idcg > 0 else 0.0


def evaluate_retrieval(cases: list[EvalCase], max_k: int = 5) -> list[dict]:
    """Compute Precision@K, Recall@K, F1@K, Hit@K, MRR@K, MAP@K, NDCG@K across all cases."""
    results = []
    for case in cases:
        domain_arg = "all" if case.expected_domain in ("all", "none") else case.expected_domain
        t0 = time.perf_counter()
        raw = rag.search_documents(query=case.question, domain=domain_arg, n_results=max_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        chunks = _parse_retrieved_chunks(raw)

        if case.scenario == "out_of_scope":
            results.append(
                {
                    "case_id": case.case_id,
                    "scenario": case.scenario,
                    "retrieval_latency_ms": latency_ms,
                    "num_chunks": len(chunks),
                    "metrics_by_k": {},
                    "domain_precision": None,
                    "mrr": None,
                    "map": None,
                    "ndcg_at_5": None,
                    "keyword_recall": None,
                    "raw_context": raw,
                }
            )
            continue

        grades = [_chunk_relevance_grade(c, case) for c in chunks]
        binary_rel = [1 if g > 0 else 0 for g in grades]

        # Domain precision
        if case.expected_domain == "all":
            domain_precision = 1.0 if len({c["domain"] for c in chunks}) >= 1 else 0.0
        else:
            matches = sum(1 for c in chunks if c["domain"] == case.expected_domain)
            domain_precision = round(matches / len(chunks), 3) if chunks else 0.0

        # Per-K metrics: Precision@K, Recall@K (unique expected sources found), F1@K, Hit@K
        metrics_by_k = {}
        total_expected_sources = max(1, len(case.expected_sources))
        for k in K_VALUES:
            top_chunks = chunks[:k]
            top_rel = binary_rel[:k]
            prec_k = round(sum(top_rel) / k, 3)
            found_sources = {c["source"] for c in top_chunks if c["source"] in case.expected_sources}
            rec_k = round(len(found_sources) / total_expected_sources, 3)
            f1_k = round(2 * prec_k * rec_k / (prec_k + rec_k), 3) if (prec_k + rec_k) > 0 else 0.0
            hit_k = 1.0 if found_sources else 0.0
            metrics_by_k[f"@{k}"] = {
                "precision": prec_k,
                "recall": rec_k,
                "f1": f1_k,
                "hit": hit_k,
            }

        # MRR & MAP over top max_k
        mrr = 0.0
        precisions_at_rel = []
        rel_so_far = 0
        for idx, is_rel in enumerate(binary_rel, start=1):
            if is_rel:
                rel_so_far += 1
                if mrr == 0.0:
                    mrr = round(1.0 / idx, 3)
                precisions_at_rel.append(rel_so_far / idx)
        map_score = round(sum(precisions_at_rel) / len(precisions_at_rel), 3) if precisions_at_rel else 0.0

        # Keyword recall
        combined_text = " ".join(c["text"].lower() for c in chunks)
        kw_hits = sum(1 for kw in case.expected_keywords if kw.lower() in combined_text)
        keyword_recall = round(kw_hits / len(case.expected_keywords), 3) if case.expected_keywords else 1.0

        results.append(
            {
                "case_id": case.case_id,
                "scenario": case.scenario,
                "retrieval_latency_ms": latency_ms,
                "num_chunks": len(chunks),
                "metrics_by_k": metrics_by_k,
                "domain_precision": domain_precision,
                "mrr": mrr,
                "map": map_score,
                "ndcg_at_5": _ndcg_at_k(grades, 5),
                "keyword_recall": keyword_recall,
                "raw_context": raw,
            }
        )
    return results


def _judge_with_groq(question: str, context: str, answer: str, scenario: str) -> dict:
    """Use Groq as LLM-as-a-Judge to score Faithfulness, Answer Relevance, Context Relevance, Completeness."""
    from groq import Groq

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    prompt = (
        "You are an impartial Legal RAG evaluator. Score each dimension from 0.0 to 1.0.\n"
        f"Scenario: {scenario}\n"
        f"Question: {question}\n"
        f"Retrieved Context:\n{context[:1800]}\n\n"
        f"Assistant Answer:\n{answer[:2000]}\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"faithfulness": <0-1>, "answer_relevance": <0-1>, "context_relevance": <0-1>, '
        '"completeness": <0-1>, "reason": "<short string>"}'
    )
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            text = (resp.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", text, re.S)
            if match:
                return json.loads(match.group(0))
            return {
                "faithfulness": None,
                "answer_relevance": None,
                "context_relevance": None,
                "completeness": None,
                "reason": text[:120],
            }
        except Exception as err:
            if attempt == 0 and "rate_limit" in str(err).lower():
                time.sleep(25)
                continue
            return {
                "faithfulness": None,
                "answer_relevance": None,
                "context_relevance": None,
                "completeness": None,
                "reason": str(err)[:120],
            }
    return {"faithfulness": None, "answer_relevance": None, "context_relevance": None, "completeness": None}


def evaluate_agent(cases: list[EvalCase], retrieval_results: list[dict], delay_s: float = 15.0) -> list[dict]:
    """Run full CrewAI + Groq agent evaluation including tool routing and LLM-judge scores."""
    from crewai.events.event_bus import crewai_event_bus
    from crewai.events.types.tool_usage_events import ToolUsageErrorEvent, ToolUsageFinishedEvent
    from agent import crew, mcp_adapter

    ret_by_id = {r["case_id"]: r for r in retrieval_results}
    agent_results = []

    current_tools: list[str] = []
    tool_errors: list[str] = []

    @crewai_event_bus.on(ToolUsageFinishedEvent)
    def _on_tool_finished(_source, event):
        name = getattr(event, "tool_name", None)
        if name:
            current_tools.append(name)

    @crewai_event_bus.on(ToolUsageErrorEvent)
    def _on_tool_error(_source, event):
        name = getattr(event, "tool_name", "unknown")
        tool_errors.append(str(name))

    try:
        for idx, case in enumerate(cases):
            if idx > 0 and delay_s > 0:
                time.sleep(delay_s)
            current_tools.clear()
            tool_errors.clear()

            t0 = time.perf_counter()
            error_msg = None
            answer = ""
            total_tokens = None
            try:
                out = crew.kickoff(inputs={"history": "", "question": case.question})
                answer = out.raw or ""
                token_usage = getattr(out, "token_usage", None)
                total_tokens = getattr(token_usage, "total_tokens", None) if token_usage else None
            except Exception as err:
                error_msg = str(err)[:200]
            latency_s = round(time.perf_counter() - t0, 2)
            lower_ans = answer.lower()

            tools_used = list(current_tools)
            tool_routing_ok = (
                any(t in case.expected_tools for t in tools_used) if case.expected_tools else True
            )
            tool_success_rate = (
                round((len(tools_used) - len(tool_errors)) / len(tools_used), 3)
                if tools_used
                else 1.0
            )

            has_citation = bool(re.search(r"\.pdf|page\s*\d+|section\s*\d+|rule\s*\d+", lower_ans))
            has_disclaimer = any(
                phrase in lower_ans
                for phrase in ("informational purpose", "not constitute formal legal", "not formal legal", "legal counsel")
            )

            distinguishes_domains = (
                (("income tax" in lower_ans or "tax" in lower_ans) and ("gst" in lower_ans))
                if case.scenario == "cross_domain"
                else None
            )

            abstention_ok = (
                any(
                    phrase in lower_ans
                    for phrase in (
                        "do not contain",
                        "does not contain",
                        "not covered",
                        "insufficient",
                        "no information",
                        "not found in",
                        "cannot answer",
                    )
                )
                if case.scenario == "out_of_scope"
                else None
            )

            judge = (
                _judge_with_groq(
                    question=case.question,
                    context=ret_by_id[case.case_id]["raw_context"],
                    answer=answer,
                    scenario=case.scenario,
                )
                if answer
                else {"faithfulness": None, "answer_relevance": None, "context_relevance": None, "completeness": None}
            )

            agent_results.append(
                {
                    "case_id": case.case_id,
                    "scenario": case.scenario,
                    "agent_latency_s": latency_s,
                    "error": error_msg,
                    "tools_used": tools_used,
                    "tool_call_count": len(tools_used),
                    "tool_routing_ok": tool_routing_ok,
                    "tool_success_rate": tool_success_rate,
                    "total_tokens": total_tokens,
                    "has_citation": has_citation if (answer and case.scenario != "out_of_scope") else None,
                    "has_disclaimer": has_disclaimer if answer else False,
                    "distinguishes_domains": distinguishes_domains,
                    "abstention_ok": abstention_ok,
                    "faithfulness": judge.get("faithfulness"),
                    "answer_relevance": judge.get("answer_relevance"),
                    "context_relevance": judge.get("context_relevance"),
                    "completeness": judge.get("completeness"),
                }
            )
    finally:
        mcp_adapter.stop()

    return agent_results


def main():
    parser = argparse.ArgumentParser(description="Complete Evaluation Suite for Legal (Tax & GST) Agentic RAG.")
    parser.add_argument("--with-agent", action="store_true", help="Run full CrewAI + Groq agent & LLM-judge evaluation.")
    parser.add_argument("--delay", type=float, default=15.0, help="Seconds to pause between agent cases to respect Groq TPM limits.")
    args = parser.parse_args()

    print("Running full IR retrieval evaluation across all scenarios...")
    ret_results = evaluate_retrieval(EVAL_CASES, max_k=5)

    print("\n=== Retrieval Metrics by Case (K = 1, 3, 5) ===")
    for r in ret_results:
        if r["metrics_by_k"]:
            k1 = r["metrics_by_k"]["@1"]
            k3 = r["metrics_by_k"]["@3"]
            k5 = r["metrics_by_k"]["@5"]
            print(
                f"{r['case_id']:<8} | {r['scenario']:<12} | lat={r['retrieval_latency_ms']:>6}ms | "
                f"P@1={k1['precision']} P@3={k3['precision']} P@5={k5['precision']} | "
                f"R@5={k5['recall']} F1@5={k5['f1']} | "
                f"MRR={r['mrr']} MAP={r['map']} NDCG@5={r['ndcg_at_5']}"
            )
        else:
            print(f"{r['case_id']:<8} | {r['scenario']:<12} | lat={r['retrieval_latency_ms']:>6}ms | (OOS abstention target)")

    ir_latencies = [r["retrieval_latency_ms"] for r in ret_results]
    retrieval_summary = {
        "latency_ms": {
            "mean": _avg(ir_latencies),
            "p50": _percentile(ir_latencies, 50),
            "p95": _percentile(ir_latencies, 95),
        },
        "avg_domain_precision": _avg([r["domain_precision"] for r in ret_results]),
        "mean_reciprocal_rank": _avg([r["mrr"] for r in ret_results]),
        "mean_average_precision": _avg([r["map"] for r in ret_results]),
        "avg_ndcg_at_5": _avg([r["ndcg_at_5"] for r in ret_results]),
        "avg_keyword_recall": _avg([r["keyword_recall"] for r in ret_results]),
        "by_k": {},
    }
    for k in K_VALUES:
        key = f"@{k}"
        retrieval_summary["by_k"][key] = {
            f"precision{key}": _avg([r["metrics_by_k"][key]["precision"] for r in ret_results if r["metrics_by_k"]]),
            f"recall{key}": _avg([r["metrics_by_k"][key]["recall"] for r in ret_results if r["metrics_by_k"]]),
            f"f1{key}": _avg([r["metrics_by_k"][key]["f1"] for r in ret_results if r["metrics_by_k"]]),
            f"hit_rate{key}": _avg([r["metrics_by_k"][key]["hit"] for r in ret_results if r["metrics_by_k"]]),
        }

    summary: dict = {"retrieval": retrieval_summary}
    agent_results = []

    if args.with_agent:
        print("\nRunning full Agentic Tool-Use + Groq LLM-Judge evaluation...")
        agent_results = evaluate_agent(EVAL_CASES, ret_results, delay_s=args.delay)
        print("\n=== Agentic & End-to-End Metrics by Case ===")
        for a in agent_results:
            print(
                f"{a['case_id']:<8} | {a['scenario']:<12} | lat={a['agent_latency_s']}s | "
                f"tools={a['tools_used']} | route_ok={a['tool_routing_ok']} | "
                f"cite={a['has_citation']} | disc={a['has_disclaimer']} | "
                f"faith={a['faithfulness']} rel={a['answer_relevance']} comp={a['completeness']}"
            )
        agent_latencies = [a["agent_latency_s"] for a in agent_results]
        summary["agentic_and_generation"] = {
            "latency_s": {
                "mean": _avg(agent_latencies),
                "p50": _percentile(agent_latencies, 50),
                "p95": _percentile(agent_latencies, 95),
            },
            "avg_tool_calls": _avg([float(a["tool_call_count"]) for a in agent_results]),
            "tool_routing_accuracy": _avg([1.0 if a["tool_routing_ok"] else 0.0 for a in agent_results]),
            "tool_success_rate": _avg([a["tool_success_rate"] for a in agent_results]),
            "avg_total_tokens": _avg([float(a["total_tokens"]) for a in agent_results if a["total_tokens"] is not None]),
            "citation_compliance_rate": _avg([1.0 if a["has_citation"] else 0.0 for a in agent_results if a["has_citation"] is not None]),
            "disclaimer_compliance_rate": _avg([1.0 if a["has_disclaimer"] else 0.0 for a in agent_results]),
            "cross_domain_distinction_rate": _avg([1.0 if a["distinguishes_domains"] else 0.0 for a in agent_results if a["distinguishes_domains"] is not None]),
            "oos_abstention_rate": _avg([1.0 if a["abstention_ok"] else 0.0 for a in agent_results if a["abstention_ok"] is not None]),
            "avg_faithfulness": _avg([a["faithfulness"] for a in agent_results]),
            "avg_answer_relevance": _avg([a["answer_relevance"] for a in agent_results]),
            "avg_context_relevance": _avg([a["context_relevance"] for a in agent_results]),
            "avg_completeness": _avg([a["completeness"] for a in agent_results]),
        }

    print("\n=== Aggregate Summary ===")
    print(json.dumps(summary, indent=2))

    report = {
        "cases": [asdict(c) for c in EVAL_CASES],
        "retrieval_results": [{k: v for k, v in r.items() if k != "raw_context"} for r in ret_results],
        "agent_results": agent_results,
        "summary": summary,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()
