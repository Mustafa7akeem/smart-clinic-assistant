# Smart Clinic Assistant

Applied AI Engineering project: a clinic reception chatbot that answers
patient questions **only from clinic documents, with citations**, and books
appointments safely through a tool-using agent. Educational project with
synthetic data only — it never diagnoses or suggests medication/doses.

## What it does
- **Document QA (RAG):** upload PDF/TXT/MD clinic documents; they are chunked,
  embedded and searched with hybrid search (BM25-style lexical + vector
  cosine, Reciprocal Rank Fusion, reranking). Answers cite sources [1], [2].
- **Booking agent (6 tools):** search documents, list doctors, list slots,
  get booking, create booking, cancel/reschedule. Any change needs explicit
  patient confirmation ("ايوه" / "yes") before it executes.
- **Safe booking:** one transaction, slot row lock (`SELECT ... FOR UPDATE`
  on PostgreSQL), unique idempotency key — retries never double-book.
- **LLM switchable via `.env`:** `offline` (default, deterministic, no key),
  `gemini`, `groq`, or local `ollama`. Provider failure falls back offline.
- **Streaming UI:** Streamlit chat over Server-Sent Events with citations
  and a Yes/No confirmation card.

## Architecture
```
Streamlit UI ──SSE──> FastAPI ──> Agent (intent routing + confirmation gate)
                                   ├─ Tools ──> PostgreSQL 17 + pgvector (Compose)
                                   │            or SQLite (zero-setup local demo)
                                   ├─ Hybrid search over document chunks
                                   └─ LLM provider (offline/Gemini/Groq/Ollama)
```
See `docs/RFC.md` for design decisions.

## Run locally (no Docker, no key)
```bash
uv sync
uv run uvicorn clinic_assistant.api:app --port 8000
# new terminal:
uv run streamlit run ui/streamlit_app.py
```
Open http://127.0.0.1:8501 — API docs at http://127.0.0.1:8000/docs

## Run with Docker Compose (PostgreSQL + pgvector)
```bash
docker compose up --build
```
UI http://127.0.0.1:8501 · API http://127.0.0.1:8000/docs

## Try the three demo flows
1. «تحليل السكر الصائم محتاج صيام قد ايه؟» → cited answer from documents.
2. «عايز دكتور قلب» / «ايه المواعيد المتاحة؟» → live database answer.
3. «احجز موعد 1 اسمي أحمد علي موبايل 01012345678» → confirmation card →
   «ايوه» → booking number. Then «الغي حجز <رقم>» with confirmation.

## Tests
```bash
uv run pytest
```

## Configuration
Copy `.env.example` to `.env`. Never commit `.env`.
