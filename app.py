import streamlit as st
import os

from src.brain_engine import BrainEngine
from src.data_loader import DataLoader
from src.vector_store_manager import VectorStoreManager

st.set_page_config(page_title="AI Corporate Brain", page_icon="🧠")

st.title("🧠 AI Corporate Brain")

# ---------- SIDEBAR ----------
st.sidebar.header("Upload Document")

uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF",
    type="pdf"
)

# CLEAR CHAT BUTTON
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

if uploaded_file:

    save_path = os.path.join("data", uploaded_file.name)

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.sidebar.success("PDF uploaded successfully.")

    # Process document
    loader = DataLoader("data")
    chunks = loader.process_data()

    manager = VectorStoreManager()

    manager.create_vector_store(chunks)

    st.sidebar.success("Vector database updated.")

    # reload engine after new index
    st.session_state.engine = BrainEngine()

# ---------- ENGINE ----------
if "engine" not in st.session_state:
    st.session_state.engine = BrainEngine()

# ---------- CHAT MEMORY ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- DISPLAY CHAT ----------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------- INPUT ----------
prompt = st.chat_input("Ask a question about your documents")

if prompt:

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            result = st.session_state.engine.get_answer(prompt)

            answer = result["answer"]
            sources = result["sources"]

            st.markdown(answer)

            if sources:
                st.markdown("📄 **Sources**")
                for s in sources:
                    st.markdown(f"- {s}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )