"""Helper bersama untuk semua skrip tutorial.

Tujuannya satu: membuat objek model LLM (Gemini via Google AI Studio) dari
konfigurasi di file `.env`, supaya tiap skrip tinggal panggil `get_model()`.

deepagents menerima objek model LangChain apa pun (turunan BaseChatModel),
jadi kita pakai ChatGoogleGenerativeAI dari paket `langchain-google-genai`.
"""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Muat variabel dari file .env ke environment (GOOGLE_API_KEY, GEMINI_MODEL).
load_dotenv()


def get_model() -> ChatGoogleGenerativeAI:
    """Bikin model Gemini berdasarkan isi .env.

    - GOOGLE_API_KEY dibaca otomatis oleh library dari environment.
    - GEMINI_MODEL menentukan model (default: gemini-2.5-flash).
    - temperature=0 -> jawaban lebih konsisten/deterministik, cocok untuk agen.

    PENTING -- thinking_budget=0 (mematikan "thinking" Gemini 2.5):
        Tanpa ini, di dalam harness deepagents (banyak tool berskema kompleks)
        Gemini 2.5 sering mengembalikan respons KOSONG tanpa memanggil tool apa
        pun, sehingga agen berhenti tanpa hasil (todos & files kosong).
        Mematikan thinking membuat tool-calling jalan normal.

    max_retries -> auto coba-ulang saat kena rate-limit (429) free tier yang ketat.
    """
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY belum di-set. Salin .env.example menjadi .env "
            "lalu isi key dari https://aistudio.google.com"
        )

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=0,
        thinking_budget=0,  # WAJIB untuk Gemini 2.5 + deepagents (lihat docstring)
        max_retries=2,  # rate-limit per-menit ditahan; kuota harian habis -> cepat berhenti
    )


# Pesan ramah saat kuota free tier habis (dipakai oleh run() di bawah).
_QUOTA_HINT = (
    "\n⚠️  Kuota free tier Gemini habis (limit ±20 request/HARI untuk gemini-2.5-flash).\n"
    "   Ini bukan bug kode — Anda kehabisan jatah harian.\n"
    "   Solusi:\n"
    "     • Tunggu reset harian (~tengah malam Pasifik / jam ~2 siang WIB), lalu jalankan hemat.\n"
    "     • Atau aktifkan billing AI Studio / pakai Ollama (lihat README bagian 7).\n"
)


def run(main_fn) -> None:
    """Jalankan main_fn(); ubah error kuota 429 jadi pesan ramah, bukan traceback.

    Pakai di tiap skrip:  if __name__ == '__main__': run(main)
    """
    try:
        main_fn()
    except Exception as e:  # noqa: BLE001 - sengaja tangkap luas untuk deteksi 429
        text = str(e)
        if "RESOURCE_EXHAUSTED" in text or "429" in text:
            print(_QUOTA_HINT)
        else:
            raise
