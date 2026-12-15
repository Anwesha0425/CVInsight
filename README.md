# CVInsight — Evidence-Backed Resume Screener

> **Evidence-backed semantic resume screener, Agentic RAG assistant, and LLM evaluation suite** — built with Flask, SentenceTransformers, FAISS, Okapi BM25, LangGraph, Pydantic v2, and Google Gemini.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey.svg)](https://flask.palletsprojects.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-ReAct-green.svg)](https://github.com/langchain-ai/langgraph)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-red.svg)](https://docs.pydantic.dev/)

---

## What It Does

1. **Evidence-Backed Two-Stage Matching (`POST /matcher`)**
   - **Stage 1 (Fast Ranking)**: Local SentenceTransformer (`all-MiniLM-L6-v2`) cosine similarity scores the signed-in recruiter's candidate pool.
   - **Stage 2 (Verified Proof)**: Google Gemini (`gemini-3.8-flash`) evaluates top candidates using Pydantic `.with_structured_output(SkillGapAnalysis)` (`match_score`, `matched_skills`, `skill_evidence`, `missing_skills`, `reasoning`). Every `skill_evidence` quote is deterministically checked verbatim against the raw resume text (`✅ Verified quote` vs `⚠️ Unverified quote`).
2. **Section-Split Hybrid Search (`POST /ask`, `mode="rag"`)**
   - Splits resumes into logical sections (`Summary`, `Experience`, `Projects`, `Technical Skills`, `Education`) and merges **Dense FAISS** (`gemini-embedding-001` with cached local `all-MiniLM-L6-v2` fallback) + **Okapi BM25** via weighted **Reciprocal Rank Fusion (RRF)**.
   - Persists FAISS indexes per recruiter under `vector_index/recruiter_<id>/` and updates incrementally on resume upload.
3. **Recruiter Login, Tenant Isolation & Prompt-Injection Defense**
   - Cookie-session authentication (`/register`, `/login`, `/logout`, `/me`) isolates SQLite candidate rows, upload paths, FAISS indexes, and agent tool calls strictly by `recruiter_id`.
   - Resume payloads are sanitized and wrapped inside `<candidate_resume>` delimiters before LLM calls; `parse_candidate_document` enforces `os.path.realpath()` containment under `examples/` and the active recruiter's upload directory.
4. **Autonomous LangGraph Recruiter Agent (`POST /ask`, `mode="agent"` / `POST /agent`)**
   - Dynamically routes across 4 tenant-scoped tools: `search_candidates_vector_db`, `filter_candidates_by_skill`, `parse_candidate_document`, and `ask_recruiter_clarification`.
5. **Dual Observability & Evaluation Benchmarks**
   - `@observe` and `TraceSpan` track latency, token counts, and estimated Gemini cost (`LangSmith` / `Langfuse`).
   - `evals/run_evals.py` compares **Before (Flat Dense FAISS)** vs **After (Section-Split Hybrid Dense + BM25 RRF)** across 100-, 50-, and 18-sample datasets.

---

## Project Structure

```text
CVInsight/
├── app/
│   ├── __init__.py                   # create_app() factory + session config + /health
│   ├── config.py                     # Pydantic BaseSettings (gemini-3.8-flash, gemini-embedding-001)
│   ├── repository.py                 # Multi-tenant SQLite CRUD (recruiters + candidates)
│   ├── tracing.py                    # @observe + TraceSpan (LangSmith / Langfuse)
│   ├── routes/
│   │   ├── auth.py                   # /register, /login, /logout, /me
│   │   ├── matcher.py                # / and /matcher (verified skill evidence + upload)
│   │   └── chat.py                   # /ask and /agent (tenant-scoped RAG & LangGraph)
│   ├── services/
│   │   ├── document_parser.py        # PDF / DOCX / TXT extraction
│   │   ├── skills_service.py         # spaCy + 173-skill taxonomy extraction
│   │   ├── embedding_service.py      # Shared ST + Gemini embeddings & Stage 1 scoring
│   │   ├── llm_service.py            # SkillGapAnalysis + verbatim quote verifier + sanitization
│   │   └── retrieval_service.py      # Section chunking + persistent FAISS + BM25 RRF
│   └── agent/
│       ├── tools.py                  # Tenant-scoped & path-hardened @tool integrations
│       └── recruiter_agent.py        # Security policy + LangGraph ReAct runner
├── templates/
│   └── index.html                    # Login UI, verified evidence cards, RAG/Agent chat
├── evals/
│   ├── benchmark_100.json            # 100-pair multi-section resume/JD benchmark
│   ├── benchmark_dataset.json        # 18-role engineering golden set
│   ├── kaggle_benchmark_dataset.json # 50-candidate, 10-category Kaggle set
│   └── run_evals.py                  # Retrieval & grounding benchmark runner (--compare-baselines)
├── scripts/
│   ├── generate_benchmark_100.py     # Generates the 100-pair multi-section benchmark
│   └── ingest_kaggle_resumes.py      # Clean & convert Kaggle CSVs to eval JSON
├── examples/
│   └── sample_resume.pdf
├── tests/
│   ├── conftest.py
│   ├── test_agent.py
│   ├── test_document_parser.py
│   ├── test_embedding_service.py
│   ├── test_retrieval_service.py
│   ├── test_routes.py
│   ├── test_security.py              # Verbatim quote proof, injection & tenant isolation tests
│   └── test_skills_service.py
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile                        # Gunicorn -> "app:create_app()" + /health
├── pyproject.toml                    # Packaging, dev extras, ruff, black, pytest
├── requirements.txt
└── run.py                            # Local development server
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/Anwesha0425/CVInsight.git
cd CVInsight
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]" -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Configure & Run

```bash
cp .env.example .env
# Set SECRET_KEY and GEMINI_API_KEY in .env
python run.py
```

Open `http://localhost:5000`, register a recruiter account to create an isolated workspace, and check `GET /health` for database status.

---

## Evaluation & Before-vs-After Results

Every benchmark below ran across **100% of samples in each dataset** using `python evals/run_evals.py --compare-baselines --no-llm`. Because offline CI runs without a live `GEMINI_API_KEY`, skill extraction & quote verification below measure **Offline Basic Text Grounding** (deterministic taxonomy + exact substring verification), while live runs with `GEMINI_API_KEY` automatically invoke **Gemini LLM-as-a-Judge**.

### Before (Flat Dense FAISS) vs. After (Section-Split Hybrid Dense + BM25 RRF)

| Dataset | Stage | MRR | Precision@1 | Precision@3 | Recall@3 | Recall@5 |
|---|---|---|---|---|---|---|
| **Kaggle Multi-Domain (50 candidates, 10 roles)** | Before (Flat Dense) | 1.0000 | 100.0% | 90.00% | 54.00% | 84.00% |
| | **After (Section Hybrid)** | **1.0000** | **100.0%** | **100.0% (+10.0%)** | **60.00% (+6.0%)** | **94.00% (+10.0%)** |
| **Golden Engineering Set (18 specialized roles)** | Before (Flat Dense) | 0.9722 | 94.44% | 51.85% | 84.26% | 86.11% |
| | **After (Section Hybrid)** | **0.9722** | **94.44%** | **50.00%** | **81.48%** | **91.67% (+5.56%)** |
| **Multi-Section 100-Pair Set (`benchmark_100.json`)** | Before (Flat Dense) | 0.9900 | 98.00% | 33.33% | 100.0% | 100.0% |
| | **After (Section Hybrid)** | **0.9650** | **93.00%** | **33.33%** | **100.0%** | **100.0%** |

> *Note on Precision@3 / Precision@5 caps:* Each query in the 100-pair set has `1` target ID (so max mathematical Precision@3 is `1/3 = 33.33%`), and many roles in the 18-role set have `1–2` targets (capping Precision@3 near `50%`).

### Grounding & Verbatim Evidence Verification (`--no-llm` Basic Text Check)

| Benchmark Pool | Samples Checked | Basic Text Grounding | Verbatim Quotes Verified | Hallucinated Skills |
|---|---|---|---|---|
| **100-Pair Multi-Section** | `100 / 100` | `100.00%` | `100.00%` | `0 / 390` |
| **50-Candidate Kaggle** | `50 / 50` | `100.00%` | `100.00%` | `0 / 122` |
| **18-Role Golden Set** | `18 / 18` | `100.00%` | `100.00%` | `0 / 45` |

```bash
# Run pytest suite (28 unit, route, security, and isolation tests)
pytest tests/ -v --tb=short

# Run 100-pair before-vs-after benchmark (offline text grounding)
python evals/run_evals.py --dataset evals/benchmark_100.json --compare-baselines --no-llm

# Run 50-candidate Kaggle benchmark (offline text grounding)
python evals/run_evals.py --dataset evals/kaggle_benchmark_dataset.json --compare-baselines --no-llm

# Run live Gemini LLM-as-a-Judge evaluation (requires GEMINI_API_KEY)
python evals/run_evals.py --dataset evals/benchmark_dataset.json
```

---

## Docker Production Run

```bash
docker build -t cvinsight .
docker run -p 5000:5000 -e SECRET_KEY=your_secret -e GEMINI_API_KEY=your_key cvinsight
```
