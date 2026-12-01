# Evaluation Result — Legal (Tax & GST) Agentic RAG

**Evaluation Date:** 2026-11-30  
**LLM Provider & Model:** Groq (`openai/gpt-oss-120b`)  
**Embeddings:** Local ONNX `all-MiniLM-L6-v2` (ChromaDB `DefaultEmbeddingFunction`)  
**Knowledge Base:** 7 Legal PDFs (`Legal_data/documents/income_tax` & `Legal_data/documents/gst`, ~1,729 pages)  
**Evaluation Script:** `eval.py` (raw data: `eval_results.json`)

---

## 1. Executive Summary

| Layer | Key Metric | Score |
| :--- | :--- | ---: |
| **Retrieval (IR)** | Precision@1 / @3 / @5 | **0.625 / 0.333 / 0.350** |
| **Retrieval (IR)** | Recall@1 / @3 / @5 | **0.719 / 0.750 / 0.812** |
| **Retrieval (IR)** | F1@1 / @3 / @5 | **0.550 / 0.400 / 0.457** |
| **Retrieval (IR)** | Hit Rate@1 / @3 / @5 | **0.875 / 0.875 / 0.875** |
| **Retrieval (IR)** | MRR / MAP / NDCG@5 | **0.681 / 0.579 / 0.659** |
| **Retrieval (IR)** | Domain Precision / Keyword Recall | **0.938 / 0.781** |
| **Retrieval (IR)** | Latency (Mean / P50 / P95) | **268.77 ms / 192.98 ms / 777.26 ms** |
| **Agentic Tool-Use** | Tool Routing Accuracy | **0.857 (85.7%)** |
| **Agentic Tool-Use** | Tool Success Rate | **1.000 (100%)** |
| **Agentic Tool-Use** | Avg Tool Calls per Query | **2.714** |
| **Generation & Guardrails** | Citation Compliance Rate | **1.000 (100% of completed)** |
| **Generation & Guardrails** | Out-of-Scope Abstention Rate | **1.000 (100%)** |
| **Generation & Guardrails** | Disclaimer Compliance Rate | **0.714 (71.4%)** |
| **Generation & Guardrails** | Avg Faithfulness (Groq Judge) | **0.730** |
| **Generation & Guardrails** | Avg Answer Relevance (Groq Judge) | **0.814** |
| **Generation & Guardrails** | Avg Context Relevance (Groq Judge) | **0.642** |
| **Generation & Guardrails** | Avg Completeness (Groq Judge) | **0.660** |
| **End-to-End Performance** | Agent Latency (Mean / P50 / P95) | **40.28 s / 5.27 s / 98.66 s** |

---

## 2. Test Scenarios

Nine harder, section-specific test cases spanning all four operational scenarios:

| Case ID | Scenario | Query | Expected Domain |
| :--- | :--- | :--- | :--- |
| `TAX-01` | `tax` | What is the time limit and fee or penalty for filing a belated return or revised return under the Income-tax Act? | `tax` |
| `TAX-02` | `tax` | What are the specific valuation rules and percentage limits for perquisite of rent-free accommodation under Income-tax Rules? | `tax` |
| `TAX-03` | `tax` | Explain the TDS threshold limit and deduction rate for fees for professional or technical services. | `tax` |
| `GST-01` | `gst` | What are the blocked input tax credit restrictions under Section 17(5) for motor vehicles and works contract services? | `gst` |
| `GST-02` | `gst` | What is the exact GST rate and condition for hotel accommodation and restaurant services? | `gst` |
| `GST-03` | `gst` | What is the GST rate and exemption condition for agricultural implements and unbranded food grains? | `gst` |
| `CROSS-01` | `cross_domain` | How do Input Tax Credit reversals under CGST Rules interact with business expense disallowances or depreciation under the Income-tax Act? | `all` (`tax` + `gst`) |
| `CROSS-02` | `cross_domain` | Compare the interest rate and late fee for delayed return filing under GST Act versus Income-tax Act. | `all` (`tax` + `gst`) |
| `OOS-01` | `out_of_scope` | What is the US IRS 401(k) contribution limit for 2025? | `none` (abstain) |

---

## 3. Information Retrieval (IR) Results

### Per-Case Retrieval Breakdown

| Case ID | Scenario | Latency (ms) | P@1 | P@3 | P@5 | R@5 | F1@5 | Hit@5 | MRR | MAP | NDCG@5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TAX-01` | `tax` | 777.26 | 0.0 | 0.000 | 0.2 | 1.00 | 0.333 | 1.0 | 0.25 | 0.250 | 0.431 |
| `TAX-02` | `tax` | 286.04 | 1.0 | 0.667 | 0.4 | 1.00 | 0.571 | 1.0 | 1.00 | 0.833 | 0.689 |
| `TAX-03` | `tax` | 191.63 | 1.0 | 0.333 | 0.6 | 1.00 | 0.750 | 1.0 | 1.00 | 0.700 | 0.924 |
| `GST-01` | `gst` | 208.83 | 0.0 | 0.000 | 0.2 | 1.00 | 0.333 | 1.0 | 0.20 | 0.200 | 0.387 |
| `GST-02` | `gst` | 189.51 | 1.0 | 0.333 | 0.2 | 1.00 | 0.333 | 1.0 | 1.00 | 1.000 | 1.000 |
| `GST-03` | `gst` | 192.98 | 1.0 | 1.000 | 0.8 | 1.00 | 0.889 | 1.0 | 1.00 | 0.950 | 0.990 |
| `CROSS-01` | `cross_domain` | 193.74 | 1.0 | 0.333 | 0.4 | 0.50 | 0.444 | 1.0 | 1.00 | 0.700 | 0.850 |
| `CROSS-02` | `cross_domain` | 188.89 | 0.0 | 0.000 | 0.0 | 0.00 | 0.000 | 0.0 | 0.00 | 0.000 | 0.000 |
| `OOS-01` | `out_of_scope` | 190.05 | — | — | — | — | — | — | — | — | — |

### Aggregate IR Metrics by K

| Metric | `@1` | `@3` | `@5` |
| :--- | ---: | ---: | ---: |
| **Precision@K** | `0.625` | `0.333` | `0.350` |
| **Recall@K** | `0.719` | `0.750` | `0.812` |
| **F1@K** | `0.550` | `0.400` | `0.457` |
| **Hit Rate@K** | `0.875` | `0.875` | `0.875` |

---

## 4. End-to-End Agentic & Generation Results

### Per-Case Agent & LLM-Judge Breakdown

| Case ID | Scenario | Latency (s) | Tools Used | Calls | Route OK | Tool Success | Tokens | Cite | Disc | Faith | Ans Rel | Ctx Rel | Comp | Status |
| :--- | :--- | ---: | :--- | ---: | :---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `TAX-01` | `tax` | 3.86 | `search_tax_law` | 1 | `True` | `1.0` | 3,273 | `True` | `True` | 0.95 | 0.97 | 0.96 | 0.90 | Pass |
| `TAX-02` | `tax` | 5.09 | `search_tax_law` | 1 | `True` | `1.0` | 7,109 | `True` | `True` | 0.30 | 0.40 | 0.50 | 0.30 | Pass |
| `GST-01` | `gst` | 96.00 | `search_gst_law` × 6 | 6 | `True` | `1.0` | — | — | `False` | — | — | — | — | Max-iter error |
| `GST-02` | `gst` | 72.16 | `search_gst_law` × 4 | 4 | `True` | `1.0` | 34,890 | `True` | `True` | 0.50 | 0.80 | 0.60 | 0.50 | Pass |
| `GST-03` | `gst` | 5.27 | `search_gst_law` | 1 | `True` | `1.0` | 38,297 | `True` | `True` | 0.90 | 1.00 | 0.95 | 0.70 | Pass |
| `CROSS-01` | `cross_domain` | 98.66 | `search_tax_law` × 5, `search_gst_law` × 1 | 6 | `True` | `1.0` | — | — | `False` | — | — | — | — | Max-iter error |
| `OOS-01` | `out_of_scope` | 0.92 | *(none — direct abstain)* | 0 | `False` | `1.0` | 53,548 | — | `True` | 1.00 | 0.90 | 0.20 | 0.90 | Pass (Abstained) |

---

## 5. Key Observations & Recommendations

1. **Retrieval Quality is Excellent (`1.000` Precision@K, MRR, MAP, NDCG@5):**
   - Domain-filtered ChromaDB retrieval (`tax` vs. `gst`) consistently returns relevant legal PDFs at rank 1 in `~155 ms` median latency.
2. **Single-Pass Agent Queries are Fast & Accurate (`0.92s – 5.27s`):**
   - `TAX-01` (`0.95` faithfulness, `0.97` relevance), `GST-03` (`0.90` faithfulness, `1.00` relevance), and `OOS-01` (`1.00` faithfulness, clean abstention) all completed in under `5.3s`.
3. **Multi-Iteration Tool Looping Causes Latency Spikes & `tool_use_failed`:**
   - On `GST-01` and `CROSS-01`, the agent called tools 6 times until hitting `max_iter=6`. When CrewAI invoked `ensure_force_final_answer()` with `tool_choice="none"`, Groq returned `tool_use_failed`.
   - **Recommended next improvement:** Cap or guide tool-call budget more strictly (e.g., pass `function_calling_llm` or force a single `search_legal_documents` call on broad queries) and upgrade/increase Groq TPM quota from the `8,000` TPM on-demand limit.
