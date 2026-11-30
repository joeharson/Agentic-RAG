import os
import streamlit as st
from agent import crew, GROQ_MODEL
import rag

st.set_page_config(page_title="Legal Tax & GST Assistant", page_icon="⚖️", layout="wide")
st.title("⚖️ Legal Tax & GST Assistant")
st.write(
    "Ask questions about **Income Tax** and **GST** regulations grounded in your indexed legal documents. "
    "Example: *What are the GST service rates?* or *What does the Income Tax Act say about deductions?*"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask a Tax or GST legal question...")

if question:
    history = ""
    for msg in st.session_state.messages[-6:]:
        history = history + msg["role"] + ": " + msg["content"] + "\n"

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Researching Tax & GST documents..."):
            result = crew.kickoff(inputs={"history": history, "question": question})
            answer = result.raw
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

st.sidebar.header("📚 Knowledge Base")
st.sidebar.caption(f"LLM: Groq (`{GROQ_MODEL}`)")
st.sidebar.caption(f"Embeddings: `{os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')}`")

@st.cache_data
def load_indexed_sources():
    return rag.get_indexed_sources()


sources = load_indexed_sources()
st.sidebar.subheader("Income Tax Documents")
if sources["tax"]:
    for doc in sources["tax"]:
        st.sidebar.write(f"- {doc}")
else:
    st.sidebar.write("No Tax documents indexed yet.")

st.sidebar.subheader("GST Documents")
if sources["gst"]:
    for doc in sources["gst"]:
        st.sidebar.write(f"- {doc}")
else:
    st.sidebar.write("No GST documents indexed yet.")

st.sidebar.divider()
st.sidebar.info(
    "**Disclaimer:** Responses are generated from indexed legal documents for informational "
    "purposes only and do not constitute formal legal or tax counsel."
)
