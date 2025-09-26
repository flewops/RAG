from fastapi import FastAPI, UploadFile
from langchain_community.vectorstores import Qdrant
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from qdrant_client import QdrantClient
import requests
import os

# ------------------------------
# Environment variables
# ------------------------------
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "localhost")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", 11434))

COLLECTION_NAME = "my_rag"

# ------------------------------
# FastAPI app
# ------------------------------
app = FastAPI()

# ------------------------------
# Initialize embeddings + Qdrant
# ------------------------------
embedding = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

@app.on_event("startup")
def init_collection():
    existing_collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing_collections:
        Qdrant.from_texts(
            ["init"],
            embedding,
            collection_name=COLLECTION_NAME,
            url=f"http://{QDRANT_HOST}:{QDRANT_PORT}"
        )

# ------------------------------
# Upload PDF and index
# ------------------------------
@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile):
    path = f"/app/{file.filename}"
    try:
        with open(path, "wb") as f:
            f.write(await file.read())
    except Exception as e:
        return {"status": "error", "message": f"Failed to save file: {e}"}

    # Load PDF
    try:
        loader = PyPDFLoader(path)
        docs = loader.load()
        if not docs:
            return {"status": "error", "message": "PDF is empty"}
    except Exception as e:
        return {"status": "error", "message": f"Failed to load PDF: {e}"}

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Index chunks in Qdrant
    try:
        Qdrant.from_documents(
            documents=chunks,
            embedding=embedding,
            collection_name=COLLECTION_NAME,
            url=f"http://{QDRANT_HOST}:{QDRANT_PORT}"
        )
    except Exception as e:
        return {"status": "error", "message": f"Failed to index in Qdrant: {e}"}

    return {"status": "indexed", "pages": len(chunks)}


@app.get("/ask")
def ask(q: str):
    # Retrieve relevant documents
    try:
        vectordb = Qdrant(
            client=client,
            collection_name=COLLECTION_NAME,
            embeddings=embedding
        )
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})
        docs = retriever.get_relevant_documents(q)
    except Exception as e:
        return {"answer": f"Error retrieving documents: {e}", "sources": []}

    # Build context and dynamic prompt
    context = "\n\n".join([d.page_content[:1000] for d in docs])  # limit size
    prompt = f"Answer the question using the context below.\n\nContext:\n{context}\n\nQuestion: {q}\nAnswer:"

    try:
        resp = requests.post(
            f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/generate",
            headers={"Content-Type": "application/json"},
            json={"model": "mistral", "prompt": prompt, "stream": False},
            timeout=600
        )
        resp.raise_for_status()
        data = resp.json()
        answer = data.get("response", "").strip()
    except requests.exceptions.RequestException as e:
        answer = f"Request failed: {e}"
    except ValueError:
        answer = f"Invalid JSON response from Ollama: {resp.text[:200]}..."

    return {"answer": answer, "sources": [d.metadata for d in docs]}
