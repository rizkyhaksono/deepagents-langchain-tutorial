# Belajar LangChain `deepagents` — dari Nol sampai Deep Research

Tutorial praktis berbahasa Indonesia untuk memahami **`deepagents`**, "harness" agen
siap pakai dari tim LangChain. Kita pakai **Google Gemini (AI Studio, gratis)** sebagai
model dan **DuckDuckGo (gratis, tanpa API key)** untuk pencarian web — jadi seluruhnya
bisa dijalankan **tanpa biaya**.

> Versi yang dipakai saat tutorial ini dibuat: `deepagents 0.6.3`, `langchain-google-genai 4.2.3`, `ddgs 9.14.4`, Python 3.12.

---

## 1. Apa itu deepagents & kenapa berguna?

Agen "biasa" umumnya cuma 1 loop: model → panggil tool → model → jawab. Begitu tugasnya
panjang dan bercabang, ia gampang kehilangan arah dan konteksnya membengkak.

`deepagents` membungkus **4 kemampuan** yang membuat agen sanggup mengerjakan tugas
panjang & kompleks (terinspirasi cara kerja Claude Code / Deep Research):

| Pilar | Tool bawaan | Gunanya |
|------|-------------|---------|
| 🧠 **Planning** | `write_todos` | Memecah tugas jadi daftar langkah yang terlacak |
| 👥 **Subagents** | `task` | Mendelegasikan sub-tugas ke agen spesialis ber-**konteks terpisah** (anti context bloat) |
| 📁 **Filesystem virtual** | `ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep` | Menyimpan hasil antar-langkah di luar percakapan |
| 📜 **System prompt detail** | — | Instruksi orkestrasi panjang yang mengatur alur kerja |

Semua itu Anda dapat hanya dengan memanggil `create_deep_agent(...)`. Di baliknya,
deepagents dibangun di atas **LangGraph** (jadi dapat streaming, checkpoint, dll).

---

## 2. Alur use case "Deep Research" (skrip 03)

```
              Pertanyaan pengguna
                      │
          ┌───────────▼───────────┐
          │  AGEN UTAMA (orchestrator)  │
          │  write_todos: pecah jadi    │
          │  3-4 sub-topik              │
          └───────────┬───────────┘
                      │  delegasi via tool `task`
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
   ┌──────────┐  ┌──────────┐  ┌──────────┐
   │researcher │  │researcher │  │researcher │   <- subagent, konteks terpisah
   │+web_search│  │+web_search│  │+web_search│
   └────┬─────┘  └────┬─────┘  └────┬─────┘
        └─────────────┼─────────────┘
                      ▼
          Agen utama menggabungkan temuan
          → tulis `laporan.md` (filesystem)
                      ▼
          Skrip menyimpan ke folder outputs/
```

---

## 3. Setup (sekali saja)

### a. Ambil API key Gemini (gratis)
1. Buka <https://aistudio.google.com> → **Get API key** (tanpa kartu kredit).
2. Salin template env lalu isi key-nya:
   ```bash
   cp .env.example .env
   # buka .env, isi GOOGLE_API_KEY=...
   ```

### b. Install dependensi
Project ini dikelola dengan [`uv`](https://docs.astral.sh/uv/). Dependensi sudah
tercatat di `pyproject.toml` / `uv.lock`, jadi cukup:
```bash
uv sync
```
> Kalau memulai dari nol sendiri: `uv add deepagents langchain-google-genai ddgs python-dotenv`

### c. Cek semuanya siap
```bash
uv run python -c "import deepagents, langchain_google_genai, ddgs; print('ok')"
uv run python -c "from common import get_model; print(get_model().invoke('halo').content)"
```
Perintah kedua harus mencetak balasan dari Gemini (membuktikan API key & nama model valid).

---

## 4. Jalankan tutorialnya (berurutan)

| Skrip | Yang dipelajari | Cara jalan |
|------|------------------|-----------|
| `01_hello_world.py` | `create_deep_agent`, tool bawaan (planning + filesystem) tanpa tool eksternal | `uv run python 01_hello_world.py` |
| `02_with_tool.py` | Membuat `@tool` sendiri (web search) + `agent.stream()` untuk melihat agen berpikir | `uv run python 02_with_tool.py` |
| `03_lite_research.py` | **Research assistant hemat kuota** (1 agen, ~5-8 panggilan) — planning + search + tulis laporan. **Cocok untuk free tier.** | `uv run python 03_lite_research.py` |
| `03_deep_research.py` | **Use case penuh (advanced)**: orchestrator + subagent + laporan. Butuh >20 panggilan → **perlu billing/Ollama** (bagian 7). | `uv run python 03_deep_research.py` |

Apa yang harus Anda lihat:
- **Skrip 01** → output memuat `TODOS` (daftar langkah) dan `FILES` berisi `rencana.md`.
  Ini bukti planning + filesystem virtual jalan **tanpa tool tambahan**.
- **Skrip 02** → di stream terlihat agen memanggil `web_search`, dan jawaban memuat URL sumber.
- **Skrip 03_lite** → muncul file `outputs/laporan.md`; `TODOS` terisi. Ini versi
  hemat yang **muat di free tier** — jalankan ini lebih dulu.
- **Skrip 03 (penuh)** → laporan bersitasi hasil orchestrator + subagent, TAPI butuh
  >20 panggilan → di free tier akan berhenti karena `429`. Jalankan setelah billing aktif
  atau pakai Ollama (bagian 7).

---

## 5. Catatan API penting (deepagents 0.6.x)

Nama parameter `deepagents` **berubah antar versi**. Di 0.6.x:
- Agen utama & subagent memakai **`system_prompt`** (versi lama: `instructions` / `prompt`).
- Subagent = dict dengan kunci wajib: `name`, `description`, `system_prompt` (opsional: `tools`, `model`).
- Output `result["files"]` = `dict[str, FileData]`, dan `FileData["content"]` adalah teksnya
  (bukan string langsung) — itulah kenapa skrip mengambil `data["content"]`.

Bila Anda pakai versi berbeda, cek dulu signature-nya:
```bash
uv run python -c "from deepagents import create_deep_agent; help(create_deep_agent)"
```

### ⚠️ Gemini 2.5 + deepagents: WAJIB matikan "thinking"
Tanpa `thinking_budget=0`, Gemini 2.5 di dalam harness deepagents (banyak tool
berskema kompleks) sering mengembalikan **respons kosong tanpa memanggil tool**
→ agen berhenti tanpa hasil (todos & files kosong). [common.py](common.py)
sudah menyetel `thinking_budget=0`. Ini sudah diverifikasi: dengan thinking mati,
agen normal memanggil `write_todos`, tool, dan `write_file`.

### ⚠️ Batas free tier sangat kecil (penting!)
Free tier AI Studio dibatasi **per request HARIAN per model**. Pada pengujian,
`gemini-2.5-flash` = **±20 request/hari**, dan model lain (mis. `gemini-2.0-flash`,
`gemini-2.5-pro`) bisa **`limit: 0`** alias tidak tersedia gratis sama sekali.
Konsekuensinya:
- Skrip **01 & 02 ringan** (~3–6 panggilan) → muat dalam jatah harian.
- Skrip **03 (multi-agent)** butuh **jauh > 20 panggilan** → **tidak akan selesai
  di free tier**. Untuk menjalankannya penuh, lihat opsi di bagian 7.

---

## 6. Troubleshooting

| Masalah | Solusi |
|--------|--------|
| `GOOGLE_API_KEY belum di-set` | Pastikan file `.env` ada dan terisi (salin dari `.env.example`). |
| Nama model ditolak / 404 | Ganti `GEMINI_MODEL` ke model yang tersedia di akun AI Studio Anda (mis. `gemini-2.5-flash`, `gemini-2.0-flash`). |
| Agen balik kosong, todos & files kosong | Pastikan `thinking_budget=0` aktif (lihat bagian 5). Tanpa itu Gemini 2.5 balik kosong di deepagents. |
| Error `429` / `RESOURCE_EXHAUSTED` | Kuota harian habis (`gemini-2.5-flash` ±20 req/hari). Tunggu reset (~tengah malam PT), kurangi jumlah pencarian, jalankan hanya skrip 01/02, atau lihat opsi bagian 7. Jika pesan menyebut `limit: 0`, model itu tidak tersedia di free tier — pakai `gemini-2.5-flash`. |
| Hasil DuckDuckGo kosong / `RatelimitException` | Kurangi `max_results`, beri jeda antar pencarian, atau coba lagi nanti. |
| `TypeError` soal `instructions`/`prompt` | Anda di versi berbeda — pakai `system_prompt` (lihat bagian 5). |

---

## 7. Menjalankan use case berat (skrip 03) di luar free tier
Skrip 03 perlu > 20 panggilan, jadi free tier tidak cukup. Pilihan:
- **Aktifkan billing AI Studio (pay-as-you-go)** — paling mudah. Limit naik drastis,
  `gemini-2.0-flash` & `gemini-2.5-pro` jadi tersedia, dan biayanya sangat murah
  untuk pemakaian belajar. Tetap pakai `common.py` apa adanya.
- **Claude / Anthropic** — deepagents memang dituning untuk Claude (paling andal,
  tak perlu `thinking_budget=0`). Ganti `common.py` ke `ChatAnthropic`. Berbayar.
- **Ollama lokal** — gratis & tanpa kuota, tapi perlu install + model tool-capable
  (qwen2.5/llama3.1). Ganti `common.py` ke `ChatOllama` dari `langchain-ollama`.

## 8. Lanjutan (kalau sudah paham)
- **Tavily** sebagai pengganti DuckDuckGo untuk kualitas search lebih baik (butuh API key gratis).
- **Human-in-the-loop**: parameter `interrupt_on=...` agar agen minta persetujuan sebelum aksi sensitif.
- Dokumentasi resmi: <https://docs.langchain.com/oss/python/deepagents/overview>
