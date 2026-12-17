"""Deterministic tool-routing agent.

Intent routing is rule-based (Arabic + English) so behaviour is testable
and identical with or without an LLM key; the LLM only phrases document
answers. Mutating actions (book / cancel / reschedule) are NEVER executed
directly: the agent stores a pending action and asks for explicit
confirmation ("ايوه" / "yes"); only then is the tool called.
"""
import re
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from . import tools
from .llm import generate_answer
from .models import Conversation

YES = {"ايوه", "أيوه", "ايوة", "نعم", "تمام", "موافق", "yes", "y", "confirm", "ok"}
NO = {"لا", "لأ", "الغاء", "إلغاء", "no", "cancel that", "n"}

SAFETY_PATTERNS = [
    r"تشخيص", r"عندي ايه", r"جرعة", r"جرعه", r"اخد دوا", r"آخد دوا",
    r"diagnos", r"what (dose|dosage)", r"prescri",
]

SPECIALTIES = {
    "قلب": "Cardiology", "cardio": "Cardiology",
    "جلد": "Dermatology", "derma": "Dermatology",
    "اطفال": "Pediatrics", "أطفال": "Pediatrics", "pediatr": "Pediatrics",
    "اسنان": "Dentistry", "أسنان": "Dentistry", "dent": "Dentistry",
    "عيون": "Ophthalmology", "ophthal": "Ophthalmology",
    "باطنة": "Internal Medicine", "باطنه": "Internal Medicine",
}


def _arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def _reply(text: str, **extra) -> dict:
    return {"answer": text, "citations": [], "confirmation": None,
            "tool_calls": [], **extra}


async def _get_conversation(session: AsyncSession, cid: str) -> Conversation:
    conv = await session.get(Conversation, cid)
    if conv is None:
        conv = Conversation(id=cid)
        session.add(conv)
        await session.commit()
    return conv


async def _execute_pending(session: AsyncSession, pending: dict) -> dict:
    action = pending["action"]
    try:
        if action == "create_booking":
            result = await tools.create_booking(session, **pending["args"])
            text = (f"تم الحجز ✅ رقم الحجز {result['id']} مع {result['doctor_name']} "
                    f"({result['specialty']}) في {result['starts_at']}.")
        elif action == "cancel_booking":
            result = await tools.cancel_or_reschedule(session, pending["args"]["booking_id"])
            text = f"تم إلغاء الحجز رقم {result['id']}."
        else:  # reschedule
            result = await tools.cancel_or_reschedule(
                session, pending["args"]["booking_id"], pending["args"]["new_slot_id"])
            text = (f"تم نقل الحجز رقم {result['id']} إلى {result['starts_at']} "
                    f"مع {result['doctor_name']}.")
    except tools.BookingConflict as exc:
        return _reply(f"معلش، ما قدرتش أنفذ: {exc}. اختار موعد تاني من المواعيد المتاحة.",
                      tool_calls=[action])
    return _reply(text, tool_calls=[action], booking=result)


async def handle_message(session: AsyncSession, conversation_id: str, message: str) -> dict:
    conv = await _get_conversation(session, conversation_id)
    text = message.strip()
    lowered = text.lower()

    # 1) Confirmation gate for any pending mutating action.
    if conv.pending_action:
        if lowered in YES:
            pending, conv.pending_action = conv.pending_action, None
            await session.commit()
            return await _execute_pending(session, pending)
        if lowered in NO:
            conv.pending_action = None
            await session.commit()
            return _reply("تمام، لغيت الطلب ومفيش أي تغيير حصل.")
        return _reply("عندي طلب مستني تأكيدك. رد بـ«ايوه» للتنفيذ أو «لا» للإلغاء.",
                      confirmation=conv.pending_action)

    # 2) Safety: no diagnosis, no doses.
    if any(re.search(p, lowered) for p in SAFETY_PATTERNS):
        return _reply(
            "أنا مساعد استقبال، ما أقدرش أشخّص أو أحدد جرعات. أقدر أحجزلك موعد "
            "مع دكتور أو أجاوبك من مستندات العيادة عن التحضير والمواعيد والأسعار."
            if _arabic(text) else
            "I am a reception assistant: I cannot diagnose or set doses. I can "
            "book you a doctor's appointment or answer from clinic documents."
        )

    # 3) Cancel / reschedule intents.
    m = re.search(r"(?:الغي|إلغاء|الغاء|cancel).*?(?:حجز|booking)?\s*#?(\d+)", lowered)
    if m and ("حجز" in lowered or "booking" in lowered or "cancel" in lowered):
        pending = {"action": "cancel_booking", "args": {"booking_id": int(m.group(1))},
                   "summary": f"إلغاء الحجز رقم {m.group(1)}"}
        conv.pending_action = pending
        await session.commit()
        return _reply(f"أكد: {pending['summary']}؟ رد بـ«ايوه» أو «لا».",
                      confirmation=pending)
    m = re.search(r"(?:انقل|تأجيل|reschedule).*?(\d+).*?(?:slot|موعد)\s*#?(\d+)", lowered)
    if m:
        pending = {"action": "reschedule_booking",
                   "args": {"booking_id": int(m.group(1)), "new_slot_id": int(m.group(2))},
                   "summary": f"نقل الحجز {m.group(1)} إلى الموعد رقم {m.group(2)}"}
        conv.pending_action = pending
        await session.commit()
        return _reply(f"أكد: {pending['summary']}؟ رد بـ«ايوه» أو «لا».",
                      confirmation=pending)

    # 4) Booking intent: needs slot id + name + phone, else guide the patient.
    if any(w in lowered for w in ["احجز", "حجز", "book"]):
        slot_m = re.search(r"(?:slot|موعد)\s*#?(\d+)", lowered)
        phone_m = re.search(r"(01\d{9}|\+?\d[\d\s-]{8,}\d)", text)
        name_m = re.search(r"(?:اسمي|الاسم|name is|name:)\s*([^\d،,]+)", text, re.I)
        if slot_m and phone_m and name_m:
            pending = {
                "action": "create_booking",
                "args": {
                    "slot_id": int(slot_m.group(1)),
                    "patient_name": name_m.group(1).strip(),
                    "patient_phone": re.sub(r"[\s-]", "", phone_m.group(1)),
                    "idempotency_key": uuid.uuid4().hex,
                },
                "summary": f"حجز الموعد رقم {slot_m.group(1)} باسم {name_m.group(1).strip()}",
            }
            conv.pending_action = pending
            await session.commit()
            return _reply(f"أكد: {pending['summary']}؟ رد بـ«ايوه» أو «لا».",
                          confirmation=pending)
        slots = await tools.list_available_slots(session, limit=5)
        listing = "\n".join(
            f"- موعد #{s['id']}: {s['doctor_name']} ({s['specialty']}) {s['starts_at']}"
            for s in slots)
        return _reply(
            "عشان أحجز محتاج رقم الموعد واسمك ورقم موبايلك، مثال: "
            "«احجز موعد 3 اسمي أحمد علي موبايل 01012345678».\n"
            f"أقرب مواعيد متاحة:\n{listing}",
            tool_calls=["list_available_slots"], slots=slots)

    # 5) Doctors / slots listing intents.
    if any(w in lowered for w in ["دكتور", "طبيب", "doctor", "تخصص"]):
        specialty = next((v for k, v in SPECIALTIES.items() if k in lowered), None)
        doctors = await tools.list_doctors(session, specialty)
        listing = "\n".join(
            f"- {d['name']} — {d['specialty']} ({d['languages']})" for d in doctors)
        return _reply(f"الدكاترة المتاحين:\n{listing}" if listing else "مفيش دكاترة في التخصص ده حالياً.",
                      tool_calls=["list_doctors"], doctors=doctors)
    if any(w in lowered for w in ["مواعيد", "متاح", "slots", "available"]):
        specialty = next((v for k, v in SPECIALTIES.items() if k in lowered), None)
        doctor_id = None
        if specialty:
            docs = await tools.list_doctors(session, specialty)
            doctor_id = docs[0]["id"] if docs else None
        slots = await tools.list_available_slots(session, doctor_id, limit=10)
        listing = "\n".join(
            f"- موعد #{s['id']}: {s['doctor_name']} ({s['specialty']}) {s['starts_at']}"
            for s in slots)
        return _reply(f"المواعيد المتاحة:\n{listing}" if listing else "مفيش مواعيد متاحة حالياً.",
                      tool_calls=["list_available_slots"], slots=slots)

    # 6) Default: grounded document QA with citations.
    passages = await tools.search_documents(session, text)
    answer, provider = await generate_answer(text, passages)
    citations = [
        {"index": i + 1, "title": p["title"], "source": p["source"],
         "document_id": p["document_id"], "chunk_id": p["chunk_id"]}
        for i, p in enumerate(passages)
    ]
    return _reply(answer, citations=citations,
                  tool_calls=["search_documents"], provider=provider)
