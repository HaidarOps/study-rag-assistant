# StudyRAG: AI University Research Assistant

StudyRAG is a retrieval-augmented generation application that allows users to upload academic PDFs, ask questions, and receive source-grounded answers with references.

## Features

- Upload academic PDFs, lecture notes, or research papers
- Extract and chunk PDF text
- Generate embeddings for document chunks
- Store and retrieve chunks using ChromaDB
- Ask questions about uploaded documents
- Generate answers using retrieved context
- Display source previews for transparency

## Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- OpenAI API
- PyMuPDF

## How It Works

1. The user uploads a PDF.
2. The app extracts text from each page.
3. The text is split into smaller chunks.
4. Each chunk is converted into an embedding.
5. ChromaDB stores the embeddings.
6. When the user asks a question, the app retrieves the most relevant chunks.
7. The LLM generates an answer using the retrieved context.
8. The app displays the answer and source snippets.

## Running Locally

Create a virtual environment:

```bash
python -m venv .venv

Activate the environment:

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Create a .env file:

cp .env.example .env

Add your OpenAI API key inside .env:

OPENAI_API_KEY=your_api_key_here
CHROMA_DB_DIR=data/chroma_db

Run the app:

streamlit run frontend/streamlit_app.py
