import streamlit as st
from rag_pipeline import answer_question
import os
from pdf_loader import load_pdf
from chunker import chunk_documents
from embedder import get_embedding_model
from vector_store import build_vector_store, save_vector_store
import config
st.title("PDF Chatbot")

with st.sidebar:
    uploaded_files = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=True)
    if st.button("Process"):
        if not uploaded_files:
            st.error("Upload PDF First")
        else:
            os.makedirs("data", exist_ok=True)
            for f in uploaded_files:
                with open(os.path.join("data", f.name), "wb") as out:
                    out.write(f.getbuffer())
            with st.spinner("Processing..."):
                docs = load_pdf("data")
                total_chars = sum(len(d.page_content.strip()) for d in docs if isinstance(d.page_content, str))
                if total_chars == 0:
                    st.error("No text found in the PDF. OCR support is currently unavailable for scanned documents.")
                    st.stop()
                chunks, total_chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)
                bad = [c for c in chunks if not isinstance(c.page_content, str)]
                st.write("Total chunks:", total_chunks, "Bad chunks:", len(bad))
                if bad:
                    st.write("Bad Chunk Type:", type(bad[0].page_content))
                    st.write("Source:", bad[0].metadata)
                for c in chunks:
                    c.page_content = c.page_content.encode("utf-8", "ignore").decode("utf-8")
                chunks = [c for c in chunks if c.page_content.strip()]
                total_chunks = len(chunks)
                model = get_embedding_model()
                index = build_vector_store(chunks, model)
                save_vector_store(index)
                
            st.success(f"Ready: {len(docs)} pages, {total_chunks} chunks")
            st.session_state.messages = []
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.write(f"**{s['source']} — Page {s['page_num'] + 1}** (score: {s['score']:.3f})")
                    st.write(s["content"][:300] + "...")

question = st.chat_input("Write your Question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
        
    with st.spinner("Thinking..."):
        try:
            answer, sources = answer_question(question)
            with st.chat_message("assistant"):
                st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
            st.rerun()
        except Exception:
            st.error("Ollama is not running.... Please reopen Ollama.")
            st.stop()
    