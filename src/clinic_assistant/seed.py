"""Seed synthetic doctors, slots (next 7 days) and clinic documents.
All data is fictional, for the educational demo only."""
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select

from .db import SessionLocal, init_db
from .ingestion import ingest_document
from .models import Doctor, Document, Slot

DOCTORS = [
    ("د. سارة محمود", "Cardiology"),
    ("د. كريم عادل", "Dermatology"),
    ("د. منى حسن", "Pediatrics"),
    ("د. عمر فاروق", "Dentistry"),
    ("د. ليلى سامي", "Ophthalmology"),
    ("د. يوسف ناصر", "Internal Medicine"),
]

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"


async def seed() -> None:
    await init_db()
    async with SessionLocal() as session:
        if await session.scalar(select(func.count()).select_from(Doctor)):
            return  # already seeded
        doctors = []
        for name, specialty in DOCTORS:
            doctor = Doctor(name=name, specialty=specialty)
            session.add(doctor)
            doctors.append(doctor)
        await session.flush()
        base = datetime.now(timezone.utc).replace(hour=9, minute=0, second=0, microsecond=0)
        for doctor in doctors:
            for day in range(1, 8):
                for hour in (9, 11, 13, 16):
                    session.add(Slot(
                        doctor_id=doctor.id,
                        starts_at=base + timedelta(days=day, hours=hour - 9),
                    ))
        await session.commit()
        if not await session.scalar(select(func.count()).select_from(Document)):
            for path in sorted(DOCS_DIR.glob("*.md")):
                await ingest_document(
                    session, title=path.stem.replace("-", " "),
                    text=path.read_text(encoding="utf-8"), source=path.name,
                )


def main() -> None:
    asyncio.run(seed())
    print("Seed complete: doctors, slots and clinic documents are ready.")


if __name__ == "__main__":
    main()
