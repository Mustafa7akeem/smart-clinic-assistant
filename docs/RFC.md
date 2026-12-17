# RFC: Smart Clinic Assistant

## Problem
Patients ask repetitive reception questions and booking by phone is slow.
A naive chatbot invents prices/preparation rules and can double-book.

## Decisions
1. **Grounded answers only.** Retrieval over clinic documents; every answer
   cites passages; empty retrieval => honest "not in the documents".
2. **Deterministic agent routing, LLM only phrases answers.** Tool calls,
   confirmation gate and safety refusals are rule-based and unit-tested, so
   behaviour is identical with/without an LLM key.
3. **Confirmation before mutation.** Book/cancel/reschedule are stored as a
   pending action; only an explicit "ايوه/yes" executes the tool.
4. **Safe booking.** Single transaction, slot row lock, unique idempotency
   key; concurrent/retry requests cannot double-book.
5. **One database.** Doctors, slots, bookings, documents, chunks and
   conversations in PostgreSQL (+pgvector) under Compose; SQLite default
   for zero-setup local demo with the same SQLAlchemy models.
6. **Offline-first embeddings/answers.** Hashing embeddings + extractive
   answers need no key/network; Gemini/Groq/Ollama are drop-in via .env.
7. **Safety scope.** Reception only: no diagnosis, no doses, synthetic data.

## Alternatives considered
- LLM function-calling for routing: flexible but non-deterministic and
  key-dependent; rejected for a defensible student demo.
- Separate vector database: extra service; pgvector keeps one database.
- React UI: Streamlit streaming is faster to build and demo.
