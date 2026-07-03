import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.prompts import RAG_ANSWER_PROMPT

load_dotenv()


CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "data/chroma_db")


def convert_chunks_to_documents(chunks: list[dict]) -> list[Document]:
    """
    Convert chunk dictionaries into LangChain Document objects.
    """
    documents = []

    for chunk in chunks:
        documents.append(
            Document(
                page_content=chunk["text"],
                metadata=chunk["metadata"],
            )
        )

    return documents


def create_vector_store(chunks: list[dict]):
    """
    Create a Chroma vector store from document chunks.
    """
    documents = convert_chunks_to_documents(chunks)

    embeddings = OpenAIEmbeddings()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR,
    )

    return vector_store


def load_vector_store():
    """
    Load an existing Chroma vector store.
    """
    embeddings = OpenAIEmbeddings()

    vector_store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings,
    )

    return vector_store


def retrieve_context(question: str, k: int = 4) -> tuple[str, list[Document]]:
    """
    Retrieve relevant document chunks for a question.
    """
    vector_store = load_vector_store()
    retrieved_docs = vector_store.similarity_search(question, k=k)

    context_blocks = []

    for index, doc in enumerate(retrieved_docs, start=1):
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page", "Unknown page")

        context_blocks.append(
            f"[Source {index}: {source}, page {page}]\n{doc.page_content}"
        )

    context = "\n\n".join(context_blocks)

    return context, retrieved_docs


def answer_question(question: str) -> dict:
    """
    Generate a source-grounded answer using retrieved context.
    """
    context, retrieved_docs = retrieve_context(question)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = RAG_ANSWER_PROMPT.format(
        context=context,
        question=question,
    )

    response = llm.invoke(prompt)

    sources = []

    for doc in retrieved_docs:
        sources.append(
            {
                "source": doc.metadata.get("source", "Unknown source"),
                "page": doc.metadata.get("page", "Unknown page"),
                "chunk": doc.metadata.get("chunk", "Unknown chunk"),
                "preview": doc.page_content[:300],
            }
        )

    return {
        "answer": response.content,
        "sources": sources,
    }
