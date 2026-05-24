"""LANGKAH 2 — Memberi agen sebuah TOOL (alat) sendiri.

Tujuan belajar:
  - Membuat custom tool dengan dekorator @tool dari LangChain.
  - Mendaftarkan tool ke agen lewat parameter tools=[...].
  - Memakai agent.stream() untuk MENGINTIP proses: planning -> panggil tool -> jawaban.

Tool di sini: pencarian web via DuckDuckGo (paket `ddgs`) yang GRATIS dan
tidak butuh API key. Docstring tool itu penting: model membacanya untuk tahu
kapan & bagaimana memakai tool tersebut.

Jalankan:  uv run python 02_with_tool.py
"""

from ddgs import DDGS
from deepagents import create_deep_agent
from langchain_core.tools import tool

from common import get_model, run


@tool
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Cari informasi terbaru di web via DuckDuckGo.

    Gunakan ini untuk fakta/berita terkini yang tidak diketahui dari ingatan.
    Mengembalikan daftar hasil berisi 'title', 'url', dan 'snippet'.
    """
    with DDGS() as ddgs:
        return [
            {"title": r["title"], "url": r["href"], "snippet": r["body"]}
            for r in ddgs.text(query, max_results=max_results)
        ]


agent = create_deep_agent(
    model=get_model(),
    tools=[web_search],  # <-- tool kita didaftarkan di sini
    system_prompt=(
        "Kamu peneliti yang teliti. Untuk pertanyaan tentang hal terkini, "
        "WAJIB pakai web_search lalu sertakan URL sumber di jawabanmu."
    ),
)


def main() -> None:
    question = "Apa itu LangGraph dan untuk apa? Beri 3 poin singkat lengkap dengan sumber (URL)."

    # stream_mode="values" -> tiap langkah kita terima SELURUH state terbaru,
    # jadi kita bisa mencetak pesan terakhir untuk melihat agen bekerja
    # tahap demi tahap (mengatur todo, memanggil web_search, lalu menjawab).
    seen = 0
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="values",
    ):
        messages = chunk.get("messages", [])
        # hanya cetak pesan yang baru muncul sejak iterasi sebelumnya
        for msg in messages[seen:]:
            msg.pretty_print()
        seen = len(messages)


if __name__ == "__main__":
    run(main)
