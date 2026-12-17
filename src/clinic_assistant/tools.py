"""The agent's six tools. Mutating tools are only called after explicit
patient confirmation (enforced in agent.py).

1. search_documents   2. list_doctors        3. list_available_slots
4. get_booking        5. create_booking      6. cancel_or_reschedule
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from .models import Booking, Doctor, Slot
from .search import hybrid_search


class BookingConflict(Exception):
    pass


async def search_documents(session: AsyncSession, query: str, limit: int = 4):
    return await hybrid_search(session, query, limit)


async def list_doctors(session: AsyncSession, specialty: str | None = None):
    stmt = select(Doctor).order_by(Doctor.specialty, Doctor.name)
    if specialty:
        stmt = stmt.where(Doctor.specialty.ilike(f"%{specialty}%"))
    doctors = (await session.scalars(stmt)).all()
    return [
        {"id": d.id, "name": d.name, "specialty": d.specialty, "languages": d.languages}
        for d in doctors
    ]


async def list_available_slots(
    session: AsyncSession, doctor_id: int | None = None, limit: int = 10
):
    stmt = (
        select(Slot)
        .options(selectinload(Slot.doctor))
        .where(Slot.is_booked.is_(False), Slot.starts_at >= datetime.now(timezone.utc))
        .order_by(Slot.starts_at)
        .limit(limit)
    )
    if doctor_id:
        stmt = stmt.where(Slot.doctor_id == doctor_id)
    slots = (await session.scalars(stmt)).all()
    return [
        {
            "id": s.id,
            "doctor_id": s.doctor_id,
            "doctor_name": s.doctor.name,
            "specialty": s.doctor.specialty,
            "starts_at": s.starts_at.isoformat(),
            "duration_min": s.duration_min,
        }
        for s in slots
    ]


def _booking_dict(b: Booking, slot: Slot) -> dict:
    return {
        "id": b.id,
        "slot_id": b.slot_id,
        "doctor_name": slot.doctor.name,
        "specialty": slot.doctor.specialty,
        "starts_at": slot.starts_at.isoformat(),
        "patient_name": b.patient_name,
        "status": b.status,
    }


async def get_booking(session: AsyncSession, booking_id: int) -> dict | None:
    booking = await session.get(Booking, booking_id)
    if booking is None:
        return None
    slot = await session.scalar(
        select(Slot).options(selectinload(Slot.doctor)).where(Slot.id == booking.slot_id)
    )
    return _booking_dict(booking, slot)


async def create_booking(
    session: AsyncSession,
    slot_id: int,
    patient_name: str,
    patient_phone: str,
    reason: str = "",
    idempotency_key: str | None = None,
) -> dict:
    """Safe booking: one transaction, slot row locked (SELECT ... FOR UPDATE
    on PostgreSQL), unique idempotency key makes retries return the same
    booking instead of double-booking."""
    key = idempotency_key or uuid.uuid4().hex
    existing = await session.scalar(
        select(Booking).where(Booking.idempotency_key == key)
    )
    if existing is not None:
        return await get_booking(session, existing.id)
    slot = await session.scalar(
        select(Slot)
        .options(selectinload(Slot.doctor))
        .where(Slot.id == slot_id)
        .with_for_update()
    )
    if slot is None:
        raise BookingConflict("slot not found")
    if slot.is_booked:
        raise BookingConflict("slot already booked")
    booking = Booking(
        slot_id=slot_id, patient_name=patient_name, patient_phone=patient_phone,
        reason=reason, idempotency_key=key,
    )
    slot.is_booked = True
    session.add(booking)
    try:
        await session.commit()
    except IntegrityError as exc:  # lost a race on the idempotency key
        await session.rollback()
        existing = await session.scalar(
            select(Booking).where(Booking.idempotency_key == key)
        )
        if existing is not None:
            return await get_booking(session, existing.id)
        raise BookingConflict("booking conflict") from exc
    await session.refresh(booking)
    return _booking_dict(booking, slot)


async def cancel_or_reschedule(
    session: AsyncSession, booking_id: int, new_slot_id: int | None = None
) -> dict:
    booking = await session.get(Booking, booking_id)
    if booking is None or booking.status != "confirmed":
        raise BookingConflict("booking not found or not active")
    old_slot = await session.scalar(
        select(Slot).options(selectinload(Slot.doctor))
        .where(Slot.id == booking.slot_id).with_for_update()
    )
    if new_slot_id is None:
        booking.status = "cancelled"
        old_slot.is_booked = False
        await session.commit()
        return _booking_dict(booking, old_slot)
    new_slot = await session.scalar(
        select(Slot).options(selectinload(Slot.doctor))
        .where(Slot.id == new_slot_id).with_for_update()
    )
    if new_slot is None or new_slot.is_booked:
        raise BookingConflict("new slot unavailable")
    old_slot.is_booked = False
    new_slot.is_booked = True
    booking.slot_id = new_slot_id
    await session.commit()
    return _booking_dict(booking, new_slot)
