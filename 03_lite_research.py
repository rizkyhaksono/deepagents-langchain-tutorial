"""LANGKAH 3 (versi RINGAN) — Research Assistant hemat kuota.

Kenapa ada versi ini?
  Skrip 03_deep_research.py memakai SUBAGENT (banyak agen peneliti paralel),
  sehingga butuh BANYAK panggilan model -> melebihi free tier Gemini (±20/hari).

  Versi "lite" ini memakai SATU agen saja (tanpa subagent). Ia tetap menunjukkan
  3 dari 4 pilar deepagents:
      * PLANNING    -> write_todos memecah tugas
      * TOOL        -> web_search mencari fakta
      * FILESYSTEM  -> menulis laporan ke 'laporan.md'
  Yang dilepas hanya delegasi subagent, supaya jumlah panggilan kecil (~5-8)
  dan muat di kuota harian gratis.

Instruksi sengaja membatasi jumlah pencarian agar hemat kuota.

Jalankan:  uv run python 03_lite_research.py
"""

import os

from ddgs import DDGS
from deepagents import create_deep_agent
from langchain_core.tools import tool

from common import get_model, run


@tool
def web_search(query: str, max_results: int = 4) -> list[dict]:
    """Cari informasi di web via DuckDuckGo (gratis, tanpa API key).

    Mengembalikan daftar hasil berisi 'title', 'url', dan 'snippet'.
    """
    with DDGS() as ddgs:
        return [
            {"title": r["title"], "url": r["href"], "snippet": r["body"]}
            for r in ddgs.text(query, max_results=max_results)
        ]


# Prompt menekankan HEMAT panggilan: maksimal 2 pencarian, lalu langsung menulis.
# (Free tier Gemini hanya ±20 request/hari, jadi jejak panggilan harus kecil.)
system_prompt = """Kamu peneliti efisien. Alur kerja:
1. Pakai write_todos SEKALI untuk membuat 2-3 langkah.
2. Lakukan MAKSIMAL 2 kali web_search saja (jangan berlebihan -- kuota sangat terbatas).
3. Setelah itu, LANGSUNG tulis laporan markdown ke file 'laporan.md' berisi:
   Judul, Ringkasan, Poin-poin utama, dan daftar Sumber (URL).
Jangan mengulang pencarian yang sama. Hemat langkah, jangan bertele-tele.
"""

agent = create_deep_agent(
    model=get_model(),
    tools=[web_search],
    system_prompt=system_prompt,
    # tanpa subagents -> jauh lebih sedikit panggilan model
)


def main() -> None:
    topik = "Apa itu LangGraph dan kegunaannya bagi developer"
    print(f"Meneliti (versi hemat kuota): {topik}\n")

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Riset singkat dan tulis laporannya ke laporan.md: {topik}",
                }
            ]
        }
    )

    # Dekomposisi tugas
    print("\n================ TODOS ================\n")
    for todo in result.get("todos", []):
        print(f"  [{todo.get('status', '?')}] {todo.get('content', todo)}")

    # Simpan filesystem virtual -> disk
    os.makedirs("outputs", exist_ok=True)
    files = result.get("files", {})
    if not files:
        print("\n(Agen tidak menulis file. Jawaban akhir:)")
        print(result["messages"][-1].content)
        return

    print("\n================ FILE TERSIMPAN ================\n")
    for name, data in files.items():
        content = data["content"] if isinstance(data, dict) else data
        path = os.path.join("outputs", os.path.basename(name))
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  tersimpan: {path}  ({len(content)} karakter)")

    print("\nSelesai. Buka outputs/ untuk membaca laporan.")


if __name__ == "__main__":
    run(main)
