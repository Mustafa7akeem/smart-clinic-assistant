import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import tools
from .agent import handle_message
from .config import settings
from .db import get_session, init_db
from .ingestion import extract_text, ingest_document
from .models import Document
from .schemas import BookingRequest, ChatRequest, DocumentTextRequest, RescheduleRequest
from .seed import seed


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    await seed()
    yield


app = FastAPI(title="Clinic Assistant API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "llm_provider": settings.llm_provider}


@app.post("/chat")
async def chat(req: ChatRequest, session: AsyncSession = Depends(get_session)):
    return await handle_message(session, req.conversation_id, req.message)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, session: AsyncSession = Depends(get_session)):
    """Server-Sent Events: status first, then the answer in word chunks,
    then citations/confirmation metadata. The UI renders tokens as they
    arrive instead of waiting for the whole reply."""
    result = await handle_message(session, req.conversation_id, req.message)

    async def events():
        yield f"data: {json.dumps({'type': 'status', 'tool_calls': result['tool_calls']}, ensure_ascii=False)}\n\n"
        for word in result["answer"].split(" "):
            yield f"data: {json.dumps({'type': 'token', 'text': word + ' '}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.01)
        meta = {k: result.get(k) for k in ("citations", "confirmation", "booking", "slots", "doctors")}
        yield f"data: {json.dumps({'type': 'done', **meta}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/doctors")
async def doctors(specialty: str | None = None, session: AsyncSession = Depends(get_session)):
    return await tools.list_doctors(session, specialty)


@app.get("/slots")
async def slots(doctor_id: int | None = None, session: AsyncSession = Depends(get_session)):
    return await tools.list_available_slots(session, doctor_id, limit=50)


@app.post("/bookings", status_code=201)
async def create_booking(req: BookingRequest, session: AsyncSession = Depends(get_session)):
    try:
        return await tools.create_booking(session, **req.model_dump())
    except tools.BookingConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/bookings/{booking_id}")
async def get_booking(booking_id: int, session: AsyncSession = Depends(get_session)):
    booking = await tools.get_booking(session, booking_id)
    if booking is None:
        raise HTTPException(404, "booking not found")
    return booking


@app.delete("/bookings/{booking_id}")
async def cancel_booking(booking_id: int, session: AsyncSession = Depends(get_session)):
    try:
        return await tools.cancel_or_reschedule(session, booking_id)
    except tools.BookingConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/bookings/{booking_id}/reschedule")
async def reschedule(booking_id: int, req: RescheduleRequest,
                     session: AsyncSession = Depends(get_session)):
    try:
        return await tools.cancel_or_reschedule(session, booking_id, req.new_slot_id)
    except tools.BookingConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/documents")
async def documents(session: AsyncSession = Depends(get_session)):
    docs = (await session.scalars(select(Document).order_by(Document.id))).all()
    return [{"id": d.id, "title": d.title, "source": d.source} for d in docs]


@app.post("/documents", status_code=201)
async def add_document(req: DocumentTextRequest, session: AsyncSession = Depends(get_session)):
    doc = await ingest_document(session, req.title, req.text, req.source, req.language)
    return {"id": doc.id, "title": doc.title}


@app.post("/documents/upload", status_code=201)
async def upload_document(file: UploadFile = File(...),
                          session: AsyncSession = Depends(get_session)):
    raw = await file.read()
    try:
        text = extract_text(file.filename or "document.txt", raw)
        doc = await ingest_document(session, file.filename or "document", text,
                                    source=file.filename or "upload")
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"id": doc.id, "title": doc.title}


@app.get("/search")
async def search(q: str, session: AsyncSession = Depends(get_session)):
    return await tools.search_documents(session, q)


def run() -> None:
    import uvicorn

    uvicorn.run("clinic_assistant.api:app", host="0.0.0.0", port=8000)
