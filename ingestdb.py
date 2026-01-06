# ingestdb.py
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_PATH = "data"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_pdf"

# 1. Initialize Embeddings and Vector Store
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,
)

# 2. Load and Split Documents
if not os.path.exists(DATA_PATH):
    os.makedirs(DATA_PATH)

loader = PyPDFDirectoryLoader(DATA_PATH)
raw_documents = loader.load()

if not raw_documents:
    print("⚠️ No PDF files found in data/")
    exit()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Increased size for better context
    chunk_overlap=100,
)
chunks = text_splitter.split_documents(raw_documents)

# 3. Intelligent ID Generation (Prevents Duplicates)


def calculate_chunk_ids(chunks):
    """
    Creates a unique ID based on: source_file + page + chunk_index
    This ensures that if you run the script twice, it won't add the same data.
    """
    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        chunk.metadata["id"] = chunk_id
    return chunks


chunks_with_ids = calculate_chunk_ids(chunks)

# 4. Add only NEW documents
existing_items = vector_store.get(include=[])  # Get existing IDs
existing_ids = set(existing_items["ids"])

new_chunks = []
new_chunk_ids = []

for chunk in chunks_with_ids:
    if chunk.metadata["id"] not in existing_ids:
        new_chunks.append(chunk)
        new_chunk_ids.append(chunk.metadata["id"])

if len(new_chunks):
    print(f"👉 Adding {len(new_chunks)} new chunks to the database...")
    vector_store.add_documents(documents=new_chunks, ids=new_chunk_ids)
else:
    print("✅ No new documents to add.")

print("📦 Total Vector DB size:", vector_store._collection.count())
