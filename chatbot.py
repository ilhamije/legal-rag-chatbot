# chatbot.py
import os
import sqlite3
from datetime import datetime

from dotenv import load_dotenv
from fastapi import Request
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
import gradio as gr

load_dotenv()

# --------------------
# Config
# --------------------
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_pdf"
EMBEDDING_MODEL = "text-embedding-3-large"
LLM_MODEL = "gpt-4o"

DB_PATH = "quota.db"
MAX_IP_DAILY = 10
MAX_GLOBAL_DAILY = 100

# --------------------
# SQLite quota DB
# --------------------


def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=5, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ip_quota (
            ip TEXT,
            date TEXT,
            count INTEGER,
            PRIMARY KEY (ip, date)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS global_quota (
            date TEXT PRIMARY KEY,
            count INTEGER
        )
    """)
    conn.close()


def today():
    return datetime.utcnow().strftime("%Y-%m-%d")


def check_quota(ip: str):
    d = today()
    conn = get_db()
    try:
        conn.execute("BEGIN")

        cur = conn.execute(
            "SELECT count FROM global_quota WHERE date = ?",
            (d,)
        )
        row = cur.fetchone()
        global_count = row[0] if row else 0
        if global_count >= MAX_GLOBAL_DAILY:
            conn.execute("ROLLBACK")
            return False, "Kuota sistem hari ini telah habis. Silakan coba besok."

        cur = conn.execute(
            "SELECT count FROM ip_quota WHERE ip = ? AND date = ?",
            (ip, d)
        )
        row = cur.fetchone()
        ip_count = row[0] if row else 0
        if ip_count >= MAX_IP_DAILY:
            conn.execute("ROLLBACK")
            return False, "Anda telah mencapai batas 10 pertanyaan per hari."

        conn.execute(
            "INSERT INTO ip_quota (ip, date, count) VALUES (?, ?, 1) "
            "ON CONFLICT(ip, date) DO UPDATE SET count = count + 1",
            (ip, d)
        )
        conn.execute(
            "INSERT INTO global_quota (date, count) VALUES (?, 1) "
            "ON CONFLICT(date) DO UPDATE SET count = count + 1",
            (d,)
        )

        conn.execute("COMMIT")
        return True, None
    except Exception:
        conn.execute("ROLLBACK")
        return False, "Terjadi kesalahan sistem."
    finally:
        conn.close()


init_db()

# --------------------
# Vector DB & LLM
# --------------------
embeddings_model = OpenAIEmbeddings(model=EMBEDDING_MODEL)

if not os.path.exists(CHROMA_PATH):
    raise RuntimeError(
        "chroma_db tidak ditemukan. Jalankan ingestdb.py terlebih dahulu.")

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH
)

db_count = vector_store._collection.count()

llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=0.2
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 6}
)

# --------------------
# RAG Pipeline
# --------------------


def stream_response(message, history, request: gr.Request):
    if not message:
        return

    # Check for the proxy header first, then fallback to direct host
    # running behind Nginx
    ip = request.headers.get("x-forwarded-for") or request.client.host

    allowed, error_msg = check_quota(ip)
    if not allowed:
        yield error_msg
        return

    docs = retriever.invoke(message)
    if not docs:
        yield "Maaf, saya tidak menemukan informasi yang relevan dalam dokumen hukum."
        return

    context_text = "\n\n---\n\n".join(
        f"SUMBER: {d.metadata.get('source', 'Unknown')}\n{d.page_content}"
        for d in docs
    )

    prompt = f"""Anda adalah asisten analisis hukum yang bertugas menjelaskan pasal undang-undang.
Gunakan TEKS ASLI di bawah ini sebagai satu-satunya referensi.

ATURAN:
1. Jangan mengubah makna norma hukum.
2. Jangan menambahkan interpretasi di luar teks.
3. Jelaskan hubungan antar ayat jika ada.
4. Gunakan struktur: Penjelasan Umum, Peran Ayat, Kesimpulan Normatif.

TEKS HUKUM:
{context_text}

PERTANYAAN USER:
{message}
"""

    out = ""
    for r in llm.stream(prompt):
        out += r.content
        yield out


# --------------------
# Gradio UI
# --------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        f"""
        ### AI Legal Assistant
        #### UU Nomor 1 tahun 2024 tentang perubahan kedua atas UU Nomor 11 tahun 2008 tentang Informasi dan Transaksi Elektronik
        #### Database: {db_count} dokumen
        #### Batas: 10 pertanyaan/IP/hari 100 pertanyaan/hari (global)
        """
    )

    gr.ChatInterface(
        fn=stream_response,
        cache_examples=False,
        examples=[
            "Pasal mana yang mengatur tentang hak cipta?",
            "Pasal berapa yang melindungi pemilik data pribadi?"
        ],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
