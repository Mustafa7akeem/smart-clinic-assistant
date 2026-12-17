"""Streamlit chat UI with streaming (SSE), citations and Yes/No
confirmation card. Run: uv run streamlit run ui/streamlit_app.py"""
import json
import os
import uuid

import httpx
import streamlit as st

API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="مساعد العيادة", page_icon="🏥")
st.title("🏥 مساعد حجز العيادة")
st.caption("اسأل عن التحضير والأسعار والمواعيد، أو احجز موعد. المساعد لا يشخّص ولا يحدد جرعات.")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []
if "confirmation" not in st.session_state:
    st.session_state.confirmation = None


def send(message: str) -> None:
    st.session_state.messages.append({"role": "user", "content": message})
    answer, meta = "", {}
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            with httpx.stream(
                "POST", f"{API}/chat/stream", timeout=60,
                json={"conversation_id": st.session_state.conversation_id,
                      "message": message},
            ) as resp:
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    if event["type"] == "token":
                        answer += event["text"]
                        placeholder.markdown(answer)
                    elif event["type"] == "done":
                        meta = event
        except httpx.HTTPError:
            answer = "الخدمة مش متاحة دلوقتي. تأكد إن الـAPI شغال على بورت 8000."
            placeholder.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.confirmation = meta.get("confirmation")
    if meta.get("citations"):
        st.session_state.messages.append({
            "role": "assistant",
            "content": "المصادر: " + "، ".join(
                f"[{c['index']}] {c['title']}" for c in meta["citations"]),
        })


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.confirmation:
    st.info(st.session_state.confirmation.get("summary", "تأكيد الطلب"))
    col_yes, col_no = st.columns(2)
    if col_yes.button("✅ أيوه، نفّذ"):
        st.session_state.confirmation = None
        send("ايوه")
        st.rerun()
    if col_no.button("❌ لا، إلغاء"):
        st.session_state.confirmation = None
        send("لا")
        st.rerun()

if prompt := st.chat_input("اكتب سؤالك أو طلب الحجز..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    send(prompt)
    st.rerun()

with st.sidebar:
    st.header("أمثلة")
    st.markdown(
        "- تحليل السكر الصائم محتاج صيام قد ايه؟\n"
        "- سعر الكشف كام وبتقبلوا تأمين؟\n"
        "- عايز دكتور قلب\n"
        "- ايه المواعيد المتاحة؟\n"
        "- احجز موعد 1 اسمي أحمد علي موبايل 01012345678"
    )
    st.header("رفع مستند (موظفين)")
    uploaded = st.file_uploader("PDF / TXT / MD", type=["pdf", "txt", "md"])
    if uploaded and st.button("إضافة للمستندات"):
        resp = httpx.post(
            f"{API}/documents/upload", timeout=60,
            files={"file": (uploaded.name, uploaded.getvalue())},
        )
        st.success("اتضاف المستند" if resp.status_code == 201 else f"خطأ: {resp.text}")
