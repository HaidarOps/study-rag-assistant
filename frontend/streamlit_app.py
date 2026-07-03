import os
import sys
import tempfile

import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.document_loader import extract_text_from_pdf, chunk_documents
from app.rag_pipeline import create_vector_store, answer_question


st.set_page_config(
    page_title="StudyRAG",
    page_icon="📚",
    layout="wide",
)

st.title("StudyRAG: AI University Research Assistant")

st.write(
    "Upload lecture notes, academic papers, or PDFs. "
    "Ask questions and get source-grounded answers."
)

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_file_path = temp_file.name

    with st.spinner("Reading and indexing document..."):
        documents = extract_text_from_pdf(temp_file_path)
        chunks = chunk_documents(documents)
        create_vector_store(chunks)

    st.success(f"Document indexed successfully. Created {len(chunks)} chunks.")

question = st.text_input("Ask a question about your document")

if st.button("Generate Answer"):
    if not question:
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving evidence and generating answer..."):
            result = answer_question(question)

        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("Sources")
        for source in result["sources"]:
            with st.expander(
                f"{source['source']} | Page {source['page']} | Chunk {source['chunk']}"
            ):
                st.write(source["preview"])
