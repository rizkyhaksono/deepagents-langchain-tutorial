"""LANGKAH 1 — Hello World deepagents.

Tujuan belajar:
  - Mengenal create_deep_agent() (cara termudah membuat "deep agent").
  - Membuktikan bahwa TANPA tool tambahan apa pun, agen sudah punya:
      * write_todos  -> alat PLANNING (memecah tugas jadi daftar langkah)
      * filesystem virtual (ls/read_file/write_file/edit_file) -> menyimpan hasil
  - Memahami bentuk INPUT (messages) dan OUTPUT (messages, todos, files).

Catatan: "filesystem" di sini VIRTUAL — file disimpan di dalam state agen
(result["files"]), bukan di hard disk. Lihat skrip 03 untuk menyimpannya ke disk.

Jalankan:  uv run python 01_hello_world.py
"""

from deepagents import create_deep_agent

from common import get_model, run

# create_deep_agent() merakit "harness" lengkap: model + tool planning +
# filesystem virtual + system prompt detail bawaan. system_prompt di bawah
# DITAMBAHKAN ke instruksi bawaan deepagents (bukan menggantinya total).
agent = create_deep_agent(
    model=get_model(),
    system_prompt=(
        "Kamu asisten belajar yang teliti. "
        "Untuk tugas apa pun, pertama pecah jadi langkah dengan write_todos, "
        "kerjakan, lalu simpan hasil akhir ke file bila diminta."
    ),
)


def main() -> None:
    # Input agen selalu berbentuk dict dengan kunci "messages".
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Buat rencana 5 langkah belajar Python untuk pemula. "
                        "Simpan hasilnya ke file bernama rencana.md."
                    ),
                }
            ]
        }
    )

    # --- 1) Jawaban akhir agen (pesan terakhir) ---
    print("\n================ JAWABAN AGEN ================\n")
    print(result["messages"][-1].content)

    # --- 2) Bukti PLANNING: daftar todo yang dibuat agen ---
    print("\n================ TODOS (bukti planning) ================\n")
    for todo in result.get("todos", []):
        # tiap todo berisi mis. {"content": ..., "status": ...}
        print(f"  [{todo.get('status', '?')}] {todo.get('content', todo)}")

    # --- 3) Bukti FILESYSTEM VIRTUAL: file yang ditulis agen ---
    # result["files"] -> dict {nama_file: FileData}, FileData punya kunci "content".
    print("\n================ FILES (filesystem virtual) ================\n")
    files = result.get("files", {})
    print("Daftar file:", list(files))
    for name, data in files.items():
        content = data["content"] if isinstance(data, dict) else data
        print(f"\n--- isi {name} ---\n{content}")


if __name__ == "__main__":
    run(main)
