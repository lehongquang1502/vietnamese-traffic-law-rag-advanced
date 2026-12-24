import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DOCUMENTS, ROOT
from src.generation.generator import citation
from src.pipeline import Pipeline

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Tra cứu giao thông", page_icon="📖", layout="wide")


@st.cache_resource(show_spinner="Đang lập chỉ mục…")
def load_pipeline(backend, sources, document_id):
    return Pipeline(backend, document_id=document_id)


st.title("Tra cứu quy định giao thông")
sources = tuple(
    (p.name, p.stat().st_mtime_ns) for p in sorted(DOCUMENTS.glob("*.json"))
)
if not sources:
    st.info("Hãy nhập văn bản bằng lệnh ingest trong README trước khi tra cứu.")
    st.stop()
with st.sidebar:
    st.header("Nguồn văn bản")
    document_id = st.selectbox(
        "Văn bản",
        [None, *(Path(name).stem for name, _ in sources)],
        format_func=lambda value: value or "Tất cả văn bản",
    )
    backend = st.radio(
        "Truy xuất",
        ["local", "bge"],
        format_func=lambda s: "Cục bộ" if s == "local" else "BGE-M3",
    )
    use_llm = st.checkbox(
        "Tổng hợp bằng Gemini",
        disabled=not os.getenv("GEMINI_API_KEY"),
        help="Gửi câu hỏi và đoạn trích đến Gemini. Cần GEMINI_API_KEY.",
    )
    limit = st.slider("Số đoạn tham khảo", 1, 5, 5)
    if st.button("Xóa hội thoại"):
        st.session_state.history = []

history = st.session_state.setdefault("history", [])
question = st.chat_input("Ví dụ: Điểm a Khoản 3 Điều 6 quy định gì?")
if question and question.strip():
    try:
        with st.spinner("Đang tra cứu…"):
            result, matches = load_pipeline(backend, sources, document_id).ask(
                question, use_llm, limit
            )
        history.append((question, result, matches))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        st.error(f"Không thể tra cứu: {exc}")
for query, result, matches in history:
    with st.chat_message("user"):
        st.write(query)
    with st.chat_message("assistant"):
        st.text(result)
        if matches:
            with st.expander("Xếp hạng và văn bản nguồn"):
                st.dataframe(
                    [
                        {
                            "Nguồn": citation(m),
                            "BM25": m["bm25_rank"],
                            "Vector": m["dense_rank"],
                            "RRF": m["rrf_rank"],
                            "Điểm": round(m["score"], 3),
                        }
                        for m in matches
                    ],
                    hide_index=True,
                )
                for i, match in enumerate(matches, 1):
                    st.markdown(f"**[{i}] {citation(match)}**")
                    st.text(match["parent"]["text"])
