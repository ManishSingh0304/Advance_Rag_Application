<div align="center">

# 🤖 Enterprise Agentic RAG

**Production-grade Agentic RAG pipeline with LangGraph, NeMo Guardrails, Portkey LLM Gateway, Qdrant Cloud, FlashRank, Gemini Embeddings, and RAGAS Evaluations.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Chat%20%26%20Eval%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20Workflow-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Cloud%20Run%20Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](Dockerfile)

[![Portkey](https://img.shields.io/badge/Portkey-LLM%20Gateway%20%26%20Cache-6366F1?style=flat-square)](https://portkey.ai/)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.3%2070B%20%2F%203.1%208B-F55036?style=flat-square)](https://groq.com/)
[![NeMo Guardrails](https://img.shields.io/badge/NVIDIA-NeMo%20Guardrails-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://github.com/NVIDIA/NeMo-Guardrails)
[![Qdrant](https://img.shields.io/badge/Qdrant-Cloud%20Vector%20DB-DC244C?style=flat-square)](https://qdrant.tech/)
[![Gemini Embeddings](https://img.shields.io/badge/Gemini-Embeddings%203072d-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Logfire](https://img.shields.io/badge/Pydantic-Logfire%20Tracing-E92063?style=flat-square)](https://pydantic.dev/logfire)
[![LangSmith](https://img.shields.io/badge/LangSmith-Observability-1C3C3C?style=flat-square)](https://smith.langchain.com/)
[![RAGAS](https://img.shields.io/badge/RAGAS-6%20Eval%20Metrics-EC4899?style=flat-square)](https://docs.ragas.io/)

[Architecture](ARCHITECTURE.md) · [Documentation Index](#-documentation-index) · [Getting Started](#-getting-started) · [Evaluation Suite](#-evaluation-suite)

</div>

---

## ✨ Key Features

- **Agentic Routing & Memory (`LangGraph`)**: Cyclic state graph (`planner` → `retriever` / `responder`) with `MemorySaver` thread-level conversation persistence.
- **Safety Gate (`NeMo Guardrails`)**: Pre-retrieval Colang + YAML input rails powered by `llama-3.1-8b-instant` to block off-topic, jailbreak, and prompt-injection requests before touching vector search.
- **Resilient LLM Gateway (`Portkey` + `Groq`)**: Unified gateway routing primary calls to `@rag/llama-3.3-70b-versatile` with retries on `429`/`503`, simple response caching (`x-portkey-cache-status`), and automatic fallback to `@brag/llama-3.1-8b-instant`.
- **Semantic Search & Local Reranking (`Qdrant` + `FlashRank`)**: Retrieves top-15 candidates from Qdrant Cloud and locally reranks to top-5 chunks using FlashRank's cross-encoder (`ms-marco-MiniLM-L-6-v2`).
- **Dual-Mode Embeddings (`Gemini` + Local Fallback)**: Generates 3072-dim embeddings via `models/gemini-embedding-2-preview` with exponential backoff and automatic fallback to local `sentence-transformers/all-mpnet-base-v2` (768-dim).
- **Local Document Ingestion**: Parses `PDF` (`pypdf`/`pdfplumber`), `HTML`, `TXT`, `DOCX`, and `PPTX` completely on-device without external OCR services, saving chunked JSON to `processed_data/`.
- **End-to-End Observability**: Nested distributed traces with **Pydantic Logfire** across FastAPI/Streamlit/nodes and agent step tracing via **LangSmith**.
- **RAGAS Evaluation Suite**: 3-tab Streamlit evaluation dashboard (`evals/app.py`) scoring Faithfulness, Answer Relevancy, Context Precision, Context Recall, Answer Correctness, plus Jaccard Tool Correctness and Guardrails evaluation.

---

## 🧠 Agent Intelligence Flow

> Full multi-layer diagrams are available in [ARCHITECTURE.md](ARCHITECTURE.md).

```mermaid
graph TD
    User((User)) --> UI[Streamlit UI]
    UI --> API[FastAPI /query]
    API --> Guard{NeMo Guardrails}
    Guard -->|Blocked| UI
    Guard -->|Pass| Planner{Planner Node}
    Planner -->|Conversational| Responder[Responder Node]
    Planner -->|Technical| Retriever[Retriever Node]
    Retriever --> Qdrant[(Qdrant Cloud)]
    Qdrant --> Reranker[FlashRank Local Reranker]
    Reranker --> Responder
    Responder --> Portkey[Portkey Gateway]
    Portkey -->|Primary| Groq70B[Groq Llama 3.3 70B]
    Portkey -.->|Fallback| Groq8B[Groq Llama 3.1 8B]
    Responder --> UI
    Responder -.-> Memory[(LangGraph MemorySaver)]
```

---

## 📁 Project Structure

```text
├── app/
│   ├── agents/
│   │   ├── nodes/               # Planner, Retriever, and Responder LangGraph nodes
│   │   ├── graph.py             # StateGraph compilation + MemorySaver checkpointer
│   │   └── state.py             # Typed AgentState schema
│   ├── gateway/                 # Portkey LLM gateway — caching, retries, Groq fallback
│   ├── guardrails/              # NeMo Guardrails Colang rules + startup gate
│   ├── ingestion/
│   │   ├── chunking/            # Paragraph-based text splitter (1500 char max)
│   │   ├── loaders/             # Local parsers — PDF, HTML, TXT, DOCX, PPTX
│   │   └── processor.py         # Universal ingestion CLI → processed_data/ & Qdrant
│   ├── services/
│   │   └── retrieval/           # Gemini/local embeddings + Qdrant search + FlashRank
│   ├── config.py                # Centralized environment variable settings
│   └── main.py                  # FastAPI entrypoint (/ , /graph , /query)
├── evals/                       # RAGAS + Guardrails evaluation pipeline & Streamlit UI
├── ui/
│   ├── app.py                   # Local Streamlit chat UI with reasoning step logs
│   └── st_cloud_ui.py           # Cloud-oriented Streamlit chat UI (st.secrets support)
├── notebooks/                   # Interactive experiments (Guardrails, Portkey, Evals)
├── processed_data/              # Parsed & chunked JSON outputs (true / noisy)
├── DOCS/                        # Architectural & operational guides (11 guides + PDFs)
├── DATA/                        # Sample datasets (true_data tracked; noisy_data gitignored)
├── ARCHITECTURE.md              # Multi-view Mermaid architecture diagrams
├── Dockerfile                   # Cloud Run production container (uses requirements-prod.txt)
├── run.py                       # One-command setup + backend & frontend launcher
├── .env.example                 # Environment variable template
├── requirements.txt             # Full local + evaluation dependencies
└── requirements-prod.txt        # Pinned production API dependencies
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Orchestration** | `LangChain` + `LangGraph` | Cyclic agent workflow & `MemorySaver` thread memory |
| **API** | `FastAPI` + `Uvicorn` | `/query` & `/graph` REST endpoints |
| **Frontend** | `Streamlit` | Interactive chat UI & 3-step evaluation dashboard |
| **LLM Gateway** | `Portkey` | Unified proxy, simple caching, retries & fallback routing |
| **LLMs** | `Groq` (`Llama 3.3 70B` / `Llama 3.1 8B`) | Reasoning, planning, synthesis, guardrails & eval judge |
| **Guardrails** | `NVIDIA NeMo Guardrails` | Input intent & jailbreak/off-topic filtering |
| **Vector DB** | `Qdrant Cloud` | Cosine similarity vector storage & retrieval |
| **Reranker** | `FlashRank` | Local ONNX cross-encoder (`ms-marco-MiniLM-L-6-v2`) |
| **Embeddings** | `Gemini` (`gemini-embedding-2-preview`) | 3072-dim embeddings (with local `all-mpnet-base-v2` fallback) |
| **Parsing** | `pypdf`, `pdfplumber`, `python-docx`, `python-pptx`, `beautifulsoup4` | 100% local multi-format document extraction |
| **Observability** | `Pydantic Logfire` + `LangSmith` | Distributed HTTP/agent tracing & token telemetry |
| **Evaluation** | `RAGAS` + `DeepEval` | 5 RAGAS metrics + Jaccard Tool Correctness + Guardrails eval |

---

## 🚀 Getting Started

### ⚡ One-Command Setup & Launch (Recommended)

Run both the FastAPI backend (`:8000`) and Streamlit UI (`:8501`) with a single command. `run.py` automatically creates `.venv` (or reuses `tenvv`), installs `requirements.txt` if missing, creates `.env` from `.env.example`, verifies required API keys, waits for the backend health check, and starts the UI:

```powershell
python run.py
```

Useful launcher flags:
- `python run.py --setup-only` — verify/install dependencies and initialize `.env` without starting servers
- `python run.py --evals` — launch the backend + RAGAS Evaluation UI (`evals/app.py`)
- `python run.py --venv` — force creating/using a local `.venv` even if global Python already has dependencies installed

### Manual Setup (Step-by-Step)

#### 1. Create a virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

#### 2. Configure environment variables

Copy `.env.example` to `.env` (or let `python run.py` create it) and fill in your keys (see [DOCS/05_ENVIRONMENT_VARIABLES.md](DOCS/05_ENVIRONMENT_VARIABLES.md) for details):

```env
# Required
GROQ_API_KEY=""
GROQ_FALLBACK_API_KEY=""
PORTKEY_API_KEY=""
QDRANT_API_KEY=""
QDRANT_CLUSTER_ENDPOINT=""        # e.g. https://your-cluster.cloud.qdrant.io:6333
GEMINI_API_KEY=""

# Optional Observability & Eval Judge
LOGFIRE_TOKEN=""
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=""
LANGSMITH_PROJECT="rag_scale_test"
BACKEND_URL="http://127.0.0.1:8000"
JUDGE_GROQ=""
```

#### 3. Run data ingestion

Parses documents under `DATA/` (note: `DATA/true_data/` is included in the repository; `DATA/noisy_data/` is excluded from Git via `.gitignore` due to its ~97 MB size), chunks text, saves JSON to `processed_data/`, and indexes vectors in Qdrant:

```powershell
python -m app.ingestion.processor DATA --wipe
```

> Use `--wipe` to drop and recreate the Qdrant collection; omit `--wipe` to append to the existing collection.

#### 4. Launch the backend & chat UI manually

```powershell
# Terminal 1 — FastAPI backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Streamlit chat UI
streamlit run ui/app.py
```

#### 5. Run with Docker (optional)

`Dockerfile` builds an API-only production image using `requirements-prod.txt` (port `8080`):

```powershell
docker build -t enterprise-agentic-rag .
docker run --env-file .env -p 8080:8080 enterprise-agentic-rag
```

---

## ☁️ Free Deployment Guide

You can deploy the full stack on free tiers with a split **Backend + Frontend** setup:

1. **Vector DB & APIs (Free Tiers)**:
   - **Qdrant Cloud**: Free 1 GB cluster (ensure `python -m app.ingestion.processor DATA` has indexed your documents first).
   - **Groq**, **Gemini**, **Portkey**, **Logfire**, **LangSmith**: Free developer tiers work out of the box.
2. **FastAPI Backend (`Dockerfile` / `requirements-prod.txt`)**:
   - Deploy `app.main:app` using `Dockerfile` (port `8080`) on a container host with a free tier (e.g., Google Cloud Run free tier, Render, Hugging Face Spaces Docker, or Koyeb).
   - **Note on free-tier RAM/cold starts**: `nemoguardrails` + `flashrank` + `onnxruntime` require ~512 MB–1 GB RAM; 512 MB instances (e.g. Render Free) may hit memory pressure or 50s+ cold-start sleep delays.
3. **Streamlit Frontend (`ui/st_cloud_ui.py` + `ui/requirements.txt`)**:
   - Deploy `ui/st_cloud_ui.py` to **Streamlit Community Cloud** (free).
   - A minimal `ui/requirements.txt` (`streamlit`, `requests`, `logfire`, `python-dotenv`) is included so Streamlit Cloud does not install heavy backend/eval dependencies (`ragas`, `sentence-transformers`, `nemoguardrails`).
   - Set `BACKEND_URL` (your deployed FastAPI URL) and optional `LOGFIRE_TOKEN` in Streamlit **App Secrets**.

---

## 🧪 Evaluation Suite

The `evals/` package benchmarks end-to-end RAG quality against `evals/golden_dataset.json` using an isolated `JUDGE_GROQ` key with built-in TPM rate-limit cooldowns:

```powershell
# Ensure the FastAPI backend is running on :8000
streamlit run evals/app.py
```

1. **Step 1 — Ground Truth**: Inspect the golden dataset samples and guardrail test cases.
2. **Step 2 — Live Pipeline**: Execute live `/query` calls and guardrails checks.
3. **Step 3 — Eval Metrics**: Score Faithfulness, Answer Relevancy, Context Precision, Context Recall, Answer Correctness, and Jaccard Tool Correctness.

---

## 📚 Documentation Index

| # | Guide | What it covers |
|---|---|---|
| 01 | [System Overview](DOCS/01_SYSTEM_OVERVIEW.md) | High-level vision and end-to-end flow |
| 02 | [Ingestion Engine](DOCS/02_INGESTION_ENGINE.md) | Document parsing and indexing pipeline |
| 03 | [Node Intelligence](DOCS/03_NODE_INTELLIGENCE.md) | Planner, Retriever, Responder internals |
| 04 | [Observability](DOCS/04_TRACING_AND_OBSERVABILITY.md) | Logfire + LangSmith tracing |
| 05 | [Environment Variables](DOCS/05_ENVIRONMENT_VARIABLES.md) | All env vars and configuration reference |
| 06 | [Known Gotchas](DOCS/06_KNOWN_GOTCHAS.md) | Non-obvious bugs and architectural decisions |
| 07 | [FlashRank Reranking](DOCS/07_FLASHRANK_RERANKING.md) | Local semantic reranker deep-dive |
| 08 | [Guardrails](DOCS/08_GUARDRAILS.md) | NeMo Guardrails implementation |
| 09 | [LLM Gateway](DOCS/09_LLM_GATEWAY.md) | Portkey routing, fallback, and observability |
| 10 | [Evals](DOCS/10_EVALS.md) | RAGAS metrics theory and token budget |
| 11 | [Evals Pipeline](DOCS/11_EVALS_PIPELINE.md) | Live eval pipeline and Streamlit demo |

---

<div align="center">

*Built for High-Scale Enterprise Document Intelligence.*

</div>
