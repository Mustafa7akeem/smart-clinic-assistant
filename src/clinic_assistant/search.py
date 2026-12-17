"""Hybrid search: lexical (BM25-style) + vector cosine, fused with
Reciprocal Rank Fusion, then a lexical-overlap rerank of the top pool."""
import math
from collections import Counter

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from .embeddings import cosine, embed, tokenize
from .models import Chunk


async def hybrid_search(session: AsyncSession, query: str, limit: int = 4) -> list[dict]:
    chunks = (
        await session.scalars(select(Chunk).options(selectinload(Chunk.document)))
    ).all()
    if not chunks:
        return []
    q_tokens = tokenize(query)
    q_vec = embed(query)
    doc_tokens = [tokenize(c.text) for c in chunks]
    avg_len = sum(len(t) for t in doc_tokens) / max(len(doc_tokens), 1)
    df = Counter()
    for toks in doc_tokens:
        df.update(set(toks))
    n = len(chunks)

    lexical: dict[int, float] = {}
    vector: dict[int, float] = {}
    for i, chunk in enumerate(chunks):
        tf = Counter(doc_tokens[i])
        score = 0.0
        for tok in set(q_tokens):
            if tok not in tf:
                continue
            idf = math.log(1 + (n - df[tok] + 0.5) / (df[tok] + 0.5))
            denom = tf[tok] + 1.5 * (0.25 + 0.75 * len(doc_tokens[i]) / (avg_len or 1))
            score += idf * (tf[tok] * 2.5) / denom
        lexical[i] = score
        vector[i] = cosine(q_vec, chunk.embedding or [])

    def ranks(scores: dict[int, float]) -> dict[int, int]:
        ordered = sorted(scores, key=lambda i: scores[i], reverse=True)
        return {idx: rank + 1 for rank, idx in enumerate(ordered)}

    lex_rank, vec_rank = ranks(lexical), ranks(vector)
    fused = {
        i: 1.0 / (60 + lex_rank[i]) + 1.0 / (60 + vec_rank[i]) for i in range(n)
    }
    pool = sorted(fused, key=lambda i: fused[i], reverse=True)[: max(limit * 3, limit)]

    # Rerank: exact query-token coverage breaks fusion ties toward passages
    # that literally contain the patient's words.
    q_set = set(q_tokens)

    def rerank_score(i: int) -> float:
        coverage = len(q_set & set(doc_tokens[i])) / max(len(q_set), 1)
        return fused[i] + 0.01 * coverage

    pool.sort(key=rerank_score, reverse=True)
    results = []
    for i in pool[:limit]:
        if lexical[i] == 0 and vector[i] < 0.05:
            continue  # nothing relevant: caller must say "not in documents"
        chunk = chunks[i]
        results.append(
            {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "title": chunk.document.title,
                "source": chunk.document.source,
                "text": chunk.text,
                "score": round(rerank_score(i), 6),
            }
        )
    return results
