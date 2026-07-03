import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_text_from_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF file page by page.
    """
    documents = []

    pdf = fitz.open(file_path)

    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text()

        if text.strip():
            documents.append(
                {
                    "text": text,
                    "metadata": {
                        "source": file_path,
                        "page": page_number,
                    },
                }
            )

    pdf.close()
    return documents


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict]:
    """
    Split extracted PDF text into chunks for retrieval.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    chunks = []

    for document in documents:
        split_texts = text_splitter.split_text(document["text"])

        for chunk_index, chunk_text in enumerate(split_texts):
            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        **document["metadata"],
                        "chunk": chunk_index,
                    },
                }
            )

    return chunks
