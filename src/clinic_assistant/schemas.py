from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class BookingRequest(BaseModel):
    slot_id: int
    patient_name: str = Field(min_length=2, max_length=120)
    patient_phone: str = Field(min_length=8, max_length=40)
    reason: str = Field(default="", max_length=300)
    idempotency_key: str | None = Field(default=None, max_length=80)


class RescheduleRequest(BaseModel):
    new_slot_id: int


class DocumentTextRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=200_000)
    source: str = "clinic"
    language: str = "ar"
