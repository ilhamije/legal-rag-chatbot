# chatbot.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
import gradio as gr

load_dotenv()

# --------------------
# Konfigurasi
# --------------------
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_pdf"
EMBEDDING_MODEL = "text-embedding-3-large"
LLM_MODEL = "gpt-4o"

# --------------------
# Inisialisasi Model & DB
# --------------------
embeddings_model = OpenAIEmbeddings(model=EMBEDDING_MODEL)

# Pastikan directory ada
if not os.path.exists(CHROMA_PATH):
    print(
        f"❌ Error: Folder '{CHROMA_PATH}' tidak ditemukan. Jalankan ingestdb.py dulu!")

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH
)

# Cek jumlah data
db_count = vector_store._collection.count()
print(f"📦 Jumlah data di Vector DB: {db_count}")

llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=0.2  # Lebih rendah agar jawaban hukum lebih presisi
)

# --------------------
# Retriever
# --------------------
# Menggunakan similarity search agar lebih konsisten memberikan hasil
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 6}
)

# --------------------
# Pipeline RAG
# --------------------


def stream_response(message, history):
    if not message:
        return

    # 1. Retrieval
    docs = retriever.invoke(message)
    print(f"🔍 Query: {message} | Dokumen ditemukan: {len(docs)}")

    if not docs:
        yield "Maaf, saya tidak menemukan informasi yang relevan dalam dokumen hukum yang tersedia."
        return

    # 2. Gabungkan Konteks
    context_text = "\n\n---\n\n".join([
        f"SUMBER: {doc.metadata.get('source', 'Unknown')}\n{doc.page_content}"
        for doc in docs
    ])

    # 3. Final Prompt (Single Stage untuk akurasi lebih baik)
    system_prompt = f"""Anda adalah asisten analisis hukum yang bertugas menjelaskan pasal undang-undang.
Gunakan TEKS ASLI di bawah ini sebagai satu-satunya referensi Anda.

ATURAN:
1. Jangan mengubah atau mengurangi makna norma hukum.
2. Jangan menambahkan interpretasi atau fakta di luar teks yang diberikan.
3. Jelaskan hubungan antar ayat jika ada referensi silang.
4. Gunakan struktur: Penjelasan Umum, Peran Ayat, dan Kesimpulan Normatif.

TEKS HUKUM:
{context_text}

PERTANYAAN USER:
{message}
"""

    # 4. Streaming Output
    partial_message = ""
    try:
        for response in llm.stream(system_prompt):
            partial_message += response.content
            yield partial_message
    except Exception as e:
        yield f"Terjadi kesalahan pada model: {str(e)}"


# --------------------
# UI Gradio
# --------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"### AI Legal Assistant (DB: {db_count} chunks)")

    chat = gr.ChatInterface(
        fn=stream_response,
        examples=["Pasal mana yang mengatur tentang hak cipta?",
                  "Pasal berapa yang melindungi pemilik data pribadi?"],
        cache_examples=False,
    )

if __name__ == "__main__":
    demo.launch(share=True)
