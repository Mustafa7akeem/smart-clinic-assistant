"""LLM providers, switchable via .env: offline | gemini | groq | ollama.

Every provider receives the same grounded prompt (retrieved passages with
citation markers). Any provider failure falls back to the offline
extractive answerer, so the demo never dies because of a key or network.
The assistant must never diagnose or suggest doses.
"""
import httpx

from .config import settings

SYSTEM = (
    "You are a clinic reception assistant. Answer ONLY from the provided "
    "clinic document passages and cite them like [1], [2]. If the passages "
    "do not contain the answer, say so plainly. Never diagnose, never "
    "suggest medication or doses. Reply in the patient's language."
)


def offline_answer(question: str, passages: list[dict]) -> str:
    arabic = any("\u0600" <= ch <= "\u06ff" for ch in question)
    if not passages:
        return (
            "المعلومة دي مش موجودة في مستندات العيادة المتاحة عندي، فمش هقدر أجاوب عليها بثقة. تقدر تسأل الاستقبال مباشرة."
            if arabic
            else "That information is not in the clinic documents I can access, so I cannot answer it reliably. Please ask reception directly."
        )
    lines = [
        ("حسب مستندات العيادة:" if arabic else "According to the clinic documents:")
    ]
    for i, p in enumerate(passages, 1):
        snippet = " ".join(p["text"].split())[:350]
        lines.append(f"[{i}] {snippet}")
    return "\n".join(lines)


async def generate_answer(question: str, passages: list[dict]) -> tuple[str, str]:
    """Return (answer, provider_used)."""
    provider = settings.llm_provider
    if provider == "offline" or not passages:
        return offline_answer(question, passages), "offline"
    context = "\n\n".join(
        f"[{i}] ({p['title']}) {p['text']}" for i, p in enumerate(passages, 1)
    )
    prompt = f"{SYSTEM}\n\nPassages:\n{context}\n\nPatient: {question}"
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            if provider == "gemini":
                model = settings.llm_model or "gemini-2.0-flash"
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": settings.llm_api_key},
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            elif provider == "groq":
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                    json={
                        "model": settings.llm_model or "llama-3.3-70b-versatile",
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
            elif provider == "ollama":
                resp = await client.post(
                    f"{settings.ollama_base_url}/api/chat",
                    json={
                        "model": settings.llm_model or "llama3.1",
                        "stream": False,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                text = resp.json()["message"]["content"]
            else:
                return offline_answer(question, passages), "offline"
        return text.strip(), provider
    except Exception:
        return offline_answer(question, passages), "offline-fallback"
