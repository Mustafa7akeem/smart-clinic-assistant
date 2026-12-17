"""Deterministic offline embeddings.

A hashing bag-of-words embedding (384-dim, L2-normalised) with Arabic
normalisation. It needs no model download and no API key, so retrieval
works identically on a student laptop and in CI. The interface is the
same one a hosted embedding model would expose: text -> list[float].
"""
import hashlib
import math
import re

from .config import settings

_ARABIC_DIACRITICS = re.compile(r"[\u064b-\u0652\u0640]")
_TOKEN = re.compile(r"[a-z0-9]+|[\u0600-\u06ff]+")

_SYNONYMS = {
    "موعد": ["حجز", "appointment", "booking"],
    "حجز": ["موعد", "appointment"],
    "دكتور": ["طبيب", "doctor"],
    "طبيب": ["دكتور", "doctor"],
    "تحليل": ["مختبر", "lab", "laboratory"],
    "صيام": ["fasting", "صائم"],
    "سعر": ["تكلفة", "price", "cost", "fee"],
    "تكلفة": ["سعر", "price"],
    "اشعة": ["أشعة", "xray", "radiology"],
    "طوارئ": ["emergency"],
    "تأمين": ["insurance"],
}


def normalize(text: str) -> str:
    text = _ARABIC_DIACRITICS.sub("", text.lower())
    return (
        text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
        .replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    )


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        expanded.extend(_SYNONYMS.get(tok, []))
    return expanded


def embed(text: str, dim: int | None = None) -> list[float]:
    dim = dim or settings.embedding_dim
    vec = [0.0] * dim
    for tok in tokenize(text):
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
