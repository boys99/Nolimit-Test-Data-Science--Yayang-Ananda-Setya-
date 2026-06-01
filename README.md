# 🏦 RAG Chatbot — Laporan Kelembagaan Bank Indonesia

> **NoLimit Indonesia — Data Scientist Hiring Test | Task C: Chatbot (RAG)**

Chatbot berbasis **Retrieval-Augmented Generation (RAG)** yang menjawab pertanyaan seputar Laporan Kelembagaan Bank Indonesia TW IV 2023. Mendukung **Bahasa Indonesia dan English**, dilengkapi kutipan halaman sumber dan relevance score.

---

## 📋 Daftar Isi

- [Demo]
- [Arsitektur]
- [Struktur File]
- [Cara Menjalankan]
- [Konfigurasi]
- [Perbaikan v2]
- [Tech Stack]
---

## 🎬 Demo

```
❓ PERTANYAAN
    Berapa cadangan devisa Indonesia pada akhir Desember 2023?

💬 JAWABAN
    Pada halaman 45, cadangan devisa Indonesia mencapai USD 146,4 miliar
    pada akhir Desember 2023, setara dengan pembiayaan 6,7 bulan impor.

📚 SUMBER (2 halaman)
    📄 Laporan_BI_TWIV2023.pdf — Halaman 45 (relevance: 0.74)
    📄 Laporan_BI_TWIV2023.pdf — Halaman 46 (relevance: 0.61)

⏱  Elapsed: 3.42s
```

---

## 🏗 Arsitektur

```
PDF Input
  → [Phase 1] PDF Parser        (PyMuPDF + multi-column block sort)
  → [Phase 2] Text Chunking     (word-based + sentence-boundary aware)
  → [Phase 3] Embedding         (paraphrase-multilingual-mpnet-base-v2)
  → [Phase 4] FAISS Index       (IndexFlatIP, cosine similarity)
  → [Phase 5] Query & Retrieve  (Top-K + min_score threshold filter)
  → [Phase 6] Prompt Builder    (context + query injection)
  → [Phase 7] LLM Generator     (google/flan-t5-large, greedy decode)
  → Answer + Citation           (file_name, page_number, relevance score)
```

| Komponen | Detail |
|---|---|
| **Embedding Model** | `paraphrase-multilingual-mpnet-base-v2` (768 dim, 50+ bahasa) |
| **Vector Store** | FAISS `IndexFlatIP` |
| **LLM** | `google/flan-t5-large` (Hugging Face, seq2seq) |
| **Retrieval** | Top-5 chunks + min_score=0.30 threshold |
| **Bahasa** | Bilingual: Indonesia + English |
| **UI** | Streamlit + Ngrok tunnel (luxury dark gold theme) |

---

## 📁 Struktur File

```
├── RAG_Bank_Indonesia_v2.ipynb   # Notebook utama jalankan dari atas ke bawah
├── streamlit_app.py              # UI Streamlit (upload ke Colab sebelum ngrok)
├── requirements.txt              # Daftar dependensi Python
├── README.md                     # Dokumentasi ini
│
├── data/
│   └── sample_docs/
│       └── *.pdf                 # Upload PDF laporan BI di sini (Phase 1)
│
└── faiss_index/                  # Auto-generated setelah Phase 4 dijalankan
    ├── index.faiss               # FAISS vector index
    └── metadata.pkl              # Chunk metadata (file, halaman, teks)
```

> `faiss_index/` dan `data/` dibuat otomatis saat notebook dijalankan. Tidak perlu dibuat manual.

---

## 🚀 Cara Menjalankan

### Prasyarat

- Google Colab (direkomendasikan, sudah include GPU gratis)
- File PDF Laporan Kelembagaan Bank Indonesia TW IV 2023
- Ngrok account gratis → [dashboard.ngrok.com](https://dashboard.ngrok.com/get-started/your-authtoken)

---

### Langkah 1 — Buka Notebook di Colab

Upload `RAG_Bank_Indonesia_v2.ipynb` ke Google Colab, lalu pilih runtime:

```
Runtime → Change runtime type → T4 GPU (direkomendasikan)
```

---

### Langkah 2 — Upload File Pendukung

Di panel kiri Colab (ikon 📁), upload file berikut ke `/content/`:

```
streamlit_app.py
```

---

### Langkah 3 — Set Ngrok Token (Secrets)

Klik ikon 🔑 di sidebar kiri Colab → **Add new secret**:

| Name | Value |
|------|-------|
| `NGROK_TOKEN` | Token dari dashboard.ngrok.com |

---

### Langkah 4 — Jalankan Notebook

Jalankan semua cell **berurutan dari atas**:

| Cell | Aksi |
|------|------|
| **0. Install** | Install semua package → **restart session setelah selesai** |
| **Imports** | Load library |
| **1. Upload PDF** | Upload file PDF laporan BI |
| **2. Config** | Inisialisasi `RAGConfig` |
| **3. Helper Functions** | Define fungsi-fungsi utama |
| **Phase 1 & 2** | Parse PDF + chunking |
| **Phase 3** | Generate embeddings (beberapa menit) |
| **Phase 4** | Build & simpan FAISS index |
| **Phase 5** | Init retriever + test retrieval |
| **Phase 6 & 7** | Load LLM + init generator |
| **Demo Q&A** | Test 5 pertanyaan otomatis |
| **Interactive** | Coba pertanyaan sendiri |
| **Streamlit** | Check `streamlit_app.py` |
| **Ngrok** | Launch app → dapat URL publik |

---

### Langkah 5 — Akses Streamlit App

Setelah cell Ngrok berhasil, akan muncul output:

```
═══════════════════════════════════════════════════════
  🏦  Bank Indonesia Knowledge Hub — LIVE!
  🌐  URL: https://xxxx.ngrok-free.app
  💡  Klik URL → klik Visit Site
  ⏱   Perlu 1-2 menit untuk load model pertama kali
═══════════════════════════════════════════════════════
```

Buka URL di browser → klik **Visit Site**.

---

## ⚙️ Konfigurasi

Semua konfigurasi terpusat di `RAGConfig` (cell 2. Konfigurasi Pipeline):

```python
@dataclass
class RAGConfig:
    embedding_model  : str   = 'paraphrase-multilingual-mpnet-base-v2'
    llm_model        : str   = 'google/flan-t5-large'
    chunk_size       : int   = 300     # kata per chunk
    overlap          : int   = 30      # overlap antar chunk
    top_k            : int   = 5       # jumlah chunk yang diambil
    min_score        : float = 0.30    # threshold relevansi minimum
    max_new_tokens   : int   = 200     # panjang jawaban LLM
    max_ctx_chars    : int   = 1800    # maksimal karakter konteks ke prompt
```

### Tips Tuning

| Masalah | Solusi |
|---------|--------|
| Jawaban tidak relevan | Naikkan `min_score` → `0.40` |
| Terlalu sedikit sumber | Naikkan `top_k` → `7` |
| Jawaban terpotong | Naikkan `max_new_tokens` → `300` |
| Chunk terlalu panjang | Turunkan `chunk_size` → `150` |
| RAM habis di Colab | Ganti `llm_model` ke `google/flan-t5-base` |

---

## 🔧 Perbaikan v2

Dibandingkan versi awal, versi ini memperbaiki:

| Area | Sebelum (v1) | Sesudah (v2) |
|------|-------------|-------------|
| **Config** | Variable global tersebar | `@dataclass RAGConfig` terpusat |
| **`clean_text()`** | Hapus `%`, `Rp`, tanda baca penting | Hanya normalisasi whitespace |
| **PDF Parsing** | `get_text('text')` — urutan salah di layout multi-kolom | Sort blocks `(y, x)` — urutan logis |
| **Chunking** | Word-based murni | + Sentence-boundary awareness |
| **Retrieval** | Top-K tanpa filter | + `min_score` threshold buang chunk tidak relevan |
| **Prompt** | Instruksi ambigu | Eksplisit: minta nomor halaman + max 4 kalimat |
| **Output LLM** | Raw output langsung ditampilkan | `_clean_answer()` hapus artefak prompt |
| **Ngrok token** | Hardcoded di kode | Colab Secrets (`NGROK_TOKEN`) |
| **Timing** | Tidak ada | Setiap `generate()` ukur `elapsed` |
| **Streamlit UI** | Dark blue theme sederhana | Luxury dark gold theme, collapsible sources, relevance score bar |

---

## 🛠 Tech Stack

| Kategori | Library | Versi |
|----------|---------|-------|
| Deep Learning | `torch` | ≥ 2.0.0 |
| LLM & Tokenizer | `transformers` | 4.46.3 |
| Embedding | `sentence-transformers` | ≥ 2.6.0 |
| Vector Search | `faiss-cpu` | ≥ 1.7.4 |
| PDF Parsing | `pymupdf` | ≥ 1.23.0 |
| Web UI | `streamlit` | ≥ 1.32.0 |
| Tunnel | `pyngrok` | ≥ 7.0.0 |
| Utilities | `numpy`, `pandas`, `tqdm`, `requests` | latest |

---

## 📌 Catatan

- Notebook ini dirancang untuk **Google Colab**. Untuk menjalankan secara lokal, ganti cell upload PDF dengan path lokal dan hapus dependency `google.colab`.
- Model `flan-t5-large` membutuhkan ~3GB RAM. Jika Colab kehabisan memory, ganti ke `google/flan-t5-base`.
- FAISS index tersimpan di `faiss_index/` dan **tidak perlu di-rebuild** selama file PDF tidak berubah.
- Session Colab akan mereset semua file jika tidak aktif terlalu lama. Simpan `faiss_index/` ke Google Drive jika perlu persistensi.

---

*Dibuat untuk NoLimit Indonesia — Data Scientist Hiring Test*
