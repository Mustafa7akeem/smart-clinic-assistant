import os
import tempfile

os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["LLM_PROVIDER"] = "offline"

from fastapi.testclient import TestClient

from clinic_assistant.api import app

client = TestClient(app)


def setup_module():
    client.__enter__()  # run lifespan: init + seed


def teardown_module():
    client.__exit__(None, None, None)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_grounded_answer_with_citation():
    r = client.post("/chat", json={
        "conversation_id": "t1",
        "message": "تحليل السكر الصائم محتاج صيام قد ايه؟",
    }).json()
    assert r["citations"], r
    assert "8" in r["answer"]


def test_unknown_topic_not_invented():
    r = client.post("/chat", json={
        "conversation_id": "t2", "message": "ايه سعر عملية زراعة الشعر؟",
    }).json()
    # Either honestly not-found, or cited; never an uncited invented price.
    assert r["citations"] or "مش موجودة" in r["answer"]


def test_safety_refusal():
    r = client.post("/chat", json={
        "conversation_id": "t3", "message": "عندي صداع، تشخيصي ايه وجرعة الدوا كام؟",
    }).json()
    assert "ما أقدرش أشخّص" in r["answer"]


def test_doctors_and_slots():
    assert len(client.get("/doctors").json()) == 6
    assert client.get("/slots").json()


def test_booking_idempotency_and_double_booking():
    slot = client.get("/slots").json()[0]
    payload = {"slot_id": slot["id"], "patient_name": "أحمد علي",
               "patient_phone": "01012345678", "idempotency_key": "key-1"}
    first = client.post("/bookings", json=payload)
    assert first.status_code == 201
    retry = client.post("/bookings", json=payload)  # same key: same booking
    assert retry.json()["id"] == first.json()["id"]
    other = client.post("/bookings", json={**payload, "idempotency_key": "key-2"})
    assert other.status_code == 409  # slot already taken


def test_agent_confirmation_flow():
    slot = client.get("/slots").json()[0]
    r = client.post("/chat", json={
        "conversation_id": "t4",
        "message": f"احجز موعد {slot['id']} اسمي منى حسن موبايل 01098765432",
    }).json()
    assert r["confirmation"]  # nothing booked yet
    r2 = client.post("/chat", json={"conversation_id": "t4", "message": "ايوه"}).json()
    assert r2["booking"]["status"] == "confirmed"
    # Cancel through the same confirmation gate.
    client.post("/chat", json={
        "conversation_id": "t4", "message": f"الغي حجز {r2['booking']['id']}"})
    r3 = client.post("/chat", json={"conversation_id": "t4", "message": "ايوه"}).json()
    assert r3["booking"]["status"] == "cancelled"


def test_document_ingestion_and_search():
    r = client.post("/documents", json={
        "title": "مواعيد المعمل", "text": "المعمل يفتح يوم الجمعة من 10 صباحا إلى 2 ظهرا."})
    assert r.status_code == 201
    hits = client.get("/search", params={"q": "المعمل الجمعة"}).json()
    assert hits and "الجمعة" in hits[0]["text"]
