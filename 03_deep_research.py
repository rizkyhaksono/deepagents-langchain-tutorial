"""LANGKAH 3 — USE CASE UTAMA: Deep Research Assistant.

Inilah contoh yang menunjukkan KENAPA deepagents berguna. Di sini keempat pilar
deepagents dipakai sekaligus:

  1. PLANNING       -> agen utama memecah pertanyaan jadi sub-topik (write_todos).
  2. SUBAGENT       -> tiap sub-topik didelegasikan ke subagent "researcher" yang
                       punya context window TERPISAH (riset banyak tanpa membuat
                       konteks agen utama membengkak).
  3. FILESYSTEM     -> hasil ditulis ke file 'laporan.md' (filesystem virtual).
  4. SYSTEM PROMPT  -> instruksi orkestrasi yang detail mengatur alur kerja.

Delegasi terjadi lewat tool bawaan `task`: agen utama memanggil subagent
seolah-olah memanggil sebuah alat. Subagent "researcher" hanya diberi tool
web_search, jadi fokus kerjanya jelas.

Di akhir, kita SIMPAN file dari filesystem virtual ke disk nyata (folder outputs/).

Jalankan:  uv run python 03_deep_research.py
"""

import os

from ddgs import DDGS
from deepagents import create_deep_agent
from langchain_core.tools import tool

from common import get_model, run


@tool
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Cari informasi di web via DuckDuckGo (gratis, tanpa API key).

    Mengembalikan daftar hasil berisi 'title', 'url', dan 'snippet'.
    """
    with DDGS() as ddgs:
        return [
            {"title": r["title"], "url": r["href"], "snippet": r["body"]}
            for r in ddgs.text(query, max_results=max_results)
        ]


# --- SUBAGENT: peneliti spesialis ---------------------------------------
# Sebuah subagent dideklarasikan sebagai dict. Kunci wajib di deepagents 0.6:
# name, description, system_prompt. (Versi lama memakai "prompt" / "instructions"
# -- selalu cek `help(create_deep_agent)` bila beda versi.)
research_subagent = {
    "name": "researcher",
    "description": (
        "Meneliti SATU sub-topik secara mendalam lewat pencarian web, lalu "
        "mengembalikan ringkasan temuan kunci beserta URL sumber. "
        "Panggil subagent ini untuk tiap sub-topik."
    ),
    "system_prompt": (
        "Kamu peneliti ahli. Lakukan beberapa kali web_search untuk sub-topik "
        "yang diberikan, bandingkan sumber, lalu tulis ringkasan padat berisi "
        "temuan utama. SELALU cantumkan URL sumber untuk tiap klaim."
    ),
    "tools": [web_search],  # subagent hanya butuh alat pencarian
}


# --- AGEN UTAMA: orchestrator -------------------------------------------
orchestrator_prompt = """Kamu adalah kepala periset yang mengkoordinasi sebuah laporan.

Alur kerja WAJIB:
1. Pakai write_todos untuk memecah pertanyaan pengguna menjadi 3-4 sub-topik fokus.
2. Untuk SETIAP sub-topik, delegasikan ke subagent 'researcher' (lewat tool task).
   Jangan mencari sendiri bila bisa didelegasikan -- biarkan subagent yang fokus.
3. Setelah semua temuan terkumpul, tulis laporan markdown yang rapi ke file
   'laporan.md' dengan struktur: Judul, Ringkasan Eksekutif, satu bagian per
   sub-topik, dan daftar Sumber (URL) di bagian akhir.
4. Update status todo selama bekerja.
"""

agent = create_deep_agent(
    model=get_model(),
    tools=[web_search],
    system_prompt=orchestrator_prompt,
    subagents=[research_subagent],
)


def main() -> None:
    topik = "Tren utama AI agents pada 2025 dan dampaknya bagi developer software"

    print(f"Meneliti: {topik}\n(ini bisa beberapa menit karena ada banyak pencarian + delegasi)\n")

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Riset topik berikut dan tulis laporannya ke file laporan.md: {topik}"
                    ),
                }
            ]
        }
    )

    # --- Tampilkan dekomposisi tugas (bukti planning + delegasi) ---
    print("\n================ TODOS ================\n")
    for todo in result.get("todos", []):
        print(f"  [{todo.get('status', '?')}] {todo.get('content', todo)}")

    # --- Simpan filesystem virtual -> disk nyata (folder outputs/) ---
    os.makedirs("outputs", exist_ok=True)
    files = result.get("files", {})
    if not files:
        print("\n(Agen tidak menulis file apa pun. Lihat jawaban akhir di bawah.)")
        print(result["messages"][-1].content)
        return

    print("\n================ FILE TERSIMPAN ================\n")
    for name, data in files.items():
        content = data["content"] if isinstance(data, dict) else data
        # cegah path aneh: ambil nama dasar file saja
        path = os.path.join("outputs", os.path.basename(name))
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  tersimpan: {path}  ({len(content)} karakter)")

    print("\nSelesai. Buka folder outputs/ untuk membaca laporan.")


if __name__ == "__main__":
    run(main)
