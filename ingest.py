import shutil
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# ── Ollama host ────────────────────────────────────────────
# Locally:       defaults to http://localhost:11434
# Kubernetes:    reads OLLAMA_HOST = http://ollama-service:11434
# Docker Compose: reads OLLAMA_HOST = http://ollama:11434
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
print(f"Using Ollama at: {OLLAMA_HOST}")

# ── Clear old index ────────────────────────────────────────
if os.path.exists("./chroma_db"):
    shutil.rmtree("./chroma_db")
    print("Cleared existing index")

# ── Load SOP documents ─────────────────────────────────────
print("Loading SOP PDF documents...")
loader = PyPDFDirectoryLoader("./sop_docs/")
docs = loader.load()
print(f"Loaded {len(docs)} pages from SOP documents")

if len(docs) == 0:
    print("ERROR: No PDF files found in ./sop_docs/ folder.")
    print("Please add PDF files to the sop_docs folder and run again.")
    exit(1)

# ── Split into chunks ──────────────────────────────────────
# chunk_size=1000  — optimised for low-spec CPU cluster
# chunk_overlap=100 — preserves context at boundaries
# Fewer chunks = faster embedding on CPU
print("Splitting documents into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} searchable chunks")

# ── Generate embeddings and save ───────────────────────────
# BATCH_SIZE=5 — small batches for low-spec CPU
# Prevents timeout errors on slow machines
print("Loading embedding model...")
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=OLLAMA_HOST
)

print("Creating Chroma vector database...")
print(f"Processing {len(chunks)} chunks in batches of 5...")
print("This will take time on CPU — do not interrupt.")

BATCH_SIZE = 5
vectordb = None

for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i:i + BATCH_SIZE]
    batch_num = (i // BATCH_SIZE) + 1
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"  Batch {batch_num}/{total_batches} ({len(batch)} chunks)...")

    if vectordb is None:
        vectordb = Chroma.from_documents(
            batch,
            embeddings,
            persist_directory="./chroma_db"
        )
    else:
        vectordb.add_documents(batch)

print(f"Done — {len(chunks)} chunks indexed and saved to ./chroma_db")
print("Your SOP assistant is ready. Start the app with: chainlit run app.py")
