"""
╔══════════════════════════════════════════════════════════════╗
║   Bank Indonesia RAG Chatbot — Streamlit UI (Premium)        ║
║   Improved by: Claude (Anthropic)                            ║
╚══════════════════════════════════════════════════════════════╝

Perbaikan UI:
- Design sistem baru: luxury dark theme dengan aksen emas BI
- Typography: Playfair Display (display) + DM Sans (body)
- Animated typing indicator
- Collapsible source cards dengan snippet preview
- Sidebar dengan stats real-time
- Welcome screen yang lebih informatif
- Smooth scroll & fade-in transitions

Perbaikan logika:
- Model loading terpisah dari cached_answer
- Score threshold filter (min_score=0.30)
- Better answer cleaning
- Error handling lebih robust
"""

import os, re, pickle, warnings, time
import numpy as np
import faiss
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
EMBEDDING_MODEL  = "paraphrase-multilingual-mpnet-base-v2"
LLM_MODEL        = "google/flan-t5-base"          # flan-t5-base untuk Streamlit (lebih ringan)
FAISS_INDEX_PATH = "faiss_index/index.faiss"
METADATA_PATH    = "faiss_index/metadata.pkl"
PDF_FOLDER       = "data/sample_docs"
TOP_K            = 5
MIN_SCORE        = 0.30                            # ← threshold baru
MAX_NEW_TOKENS   = 128
MAX_CTX_CHARS    = 1200

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="BI Knowledge Hub",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS — Luxury Dark Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    -webkit-font-smoothing: antialiased;
}

/* ── Background ── */
.stApp {
    background: #080c14 !important;
    background-image:
        radial-gradient(ellipse 80% 40% at 10% 0%, rgba(180,140,60,0.06) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 100%, rgba(30,60,120,0.10) 0%, transparent 60%) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"] { visibility: hidden !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1220 0%, #0a0f1a 100%) !important;
    border-right: 1px solid rgba(180,140,60,0.15) !important;
}
[data-testid="stSidebar"] * { color: #c8d0e0 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #e8d5a3 !important;
    font-family: 'Playfair Display', serif !important;
}

/* ── Sidebar Buttons ── */
[data-testid="stSidebar"] .stButton > button {
    background: rgba(180,140,60,0.07) !important;
    border: 1px solid rgba(180,140,60,0.20) !important;
    color: #c8d0e0 !important;
    border-radius: 8px !important;
    font-size: 0.83rem !important;
    font-family: 'DM Sans', sans-serif !important;
    text-align: left !important;
    width: 100% !important;
    padding: 0.5rem 0.75rem !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(180,140,60,0.18) !important;
    border-color: rgba(180,140,60,0.50) !important;
    color: #e8d5a3 !important;
    transform: translateX(3px) !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: rgba(180,140,60,0.04) !important;
    border: 1px solid rgba(180,140,60,0.15) !important;
    border-top: 2px solid rgba(180,140,60,0.60) !important;
    border-radius: 10px !important;
    padding: 0.9rem 1rem !important;
}
[data-testid="stMetricLabel"] { color: #8a9bb5 !important; font-size: 0.72rem !important; text-transform: uppercase !important; letter-spacing: 0.08em !important; }
[data-testid="stMetricValue"] { color: #e8d5a3 !important; font-weight: 700 !important; font-size: 1.1rem !important; }

/* ── Chat input ── */
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] input,
.stChatInputContainer textarea {
    background: #111827 !important;
    color: #e2e8f0 !important;
    border: 1.5px solid rgba(180,140,60,0.25) !important;
    border-radius: 14px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    caret-color: #e8d5a3 !important;
}
[data-testid="stChatInput"]:focus-within textarea,
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(180,140,60,0.60) !important;
    box-shadow: 0 0 0 3px rgba(180,140,60,0.10) !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(17,24,39,0.6) !important;
    border: 1px solid rgba(180,140,60,0.12) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}
[data-testid="stExpander"] summary {
    color: #8a9bb5 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.03em !important;
}
[data-testid="stExpander"] summary:hover { color: #e8d5a3 !important; }

/* ── Divider ── */
hr { border-color: rgba(180,140,60,0.12) !important; }

/* ── Download button ── */
.stDownloadButton > button {
    background: transparent !important;
    border: 1px solid rgba(180,140,60,0.25) !important;
    color: #8a9bb5 !important;
    border-radius: 7px !important;
    font-size: 0.78rem !important;
    padding: 0.3rem 0.8rem !important;
    transition: all 0.2s !important;
}
.stDownloadButton > button:hover {
    background: rgba(180,140,60,0.10) !important;
    color: #e8d5a3 !important;
    border-color: rgba(180,140,60,0.50) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] * { color: #e8d5a3 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0d1220; }
::-webkit-scrollbar-thumb { background: rgba(180,140,60,0.30); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(180,140,60,0.55); }

/* ── Fade-in animation ── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fade-up { animation: fadeUp 0.4s ease forwards; }

/* ── Dot pulse (typing indicator) ── */
@keyframes pulse { 0%,80%,100% { transform: scale(0.7); opacity:0.4; } 40% { transform: scale(1.0); opacity:1; } }
.dot { width:7px; height:7px; background:#e8d5a3; border-radius:50%; display:inline-block; margin:0 2px; animation: pulse 1.2s infinite ease-in-out; }
.dot:nth-child(2) { animation-delay: 0.2s; }
.dot:nth-child(3) { animation-delay: 0.4s; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────
def extract_printed_page(text: str, fallback: int) -> int:
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    for line in (lines[:3] + lines[-3:]):
        if re.fullmatch(r'\d{1,4}', line):
            n = int(line)
            if 1 <= n <= 500:
                return n
    return fallback


def clean_answer(text: str) -> str:
    if "JAWABAN LANGSUNG:" in text:
        text = text.split("JAWABAN LANGSUNG:")[-1]
    elif "JAWABAN:" in text:
        text = text.split("JAWABAN:")[-1]
    text = re.sub(r'\[Hal\.\d+\]', '', text)
    text = re.sub(r'\[Sumber:[^\]]+\]', '', text)
    noise_starts = ["HANYA:", "1-3 kalimat", "Jawab HANYA", "Informasi tidak tersedia"]
    for n in noise_starts:
        if text.strip().startswith(n):
            text = ""
            break
    lines = [l.strip() for l in text.splitlines() if l.strip() and not re.fullmatch(r'\d+', l.strip())]
    text = ' '.join(lines).strip()
    if len(text) > 800:
        sents = re.split(r'(?<=[.!?])\s+', text)
        text = ' '.join(sents[:5]).strip()
    return text


def build_prompt(query: str, chunks: list) -> str:
    budget, parts = MAX_CTX_CHARS, []
    for c in chunks:
        pg = extract_printed_page(c.get("text", ""), c["page_number"])
        snippet = c["text"][:budget]
        part = f"[Hal.{pg}] {snippet}"
        if budget - len(part) < 0:
            break
        parts.append(part)
        budget -= len(part)
    ctx = " ".join(parts)
    return (
        "Kamu adalah asisten dokumen resmi Bank Indonesia.\n"
        "Berdasarkan potongan dokumen di bawah, jawab pertanyaan secara LANGSUNG dan INFORMATIF.\n"
        "Sertakan nomor halaman sumber dalam jawaban. "
        "Jawab dalam bahasa yang sama dengan pertanyaan. Maksimal 4 kalimat.\n\n"
        f"DOKUMEN:\n{ctx}\n\n"
        f"PERTANYAAN: {query}\n"
        "JAWABAN LANGSUNG:"
    )


def make_source(c: dict) -> dict:
    pg = extract_printed_page(c.get("text", ""), c["page_number"])
    return {
        "file":    c["file_name"],
        "page":    pg,
        "snippet": c.get("text", "")[:400],
        "score":   c.get("score", 0),
    }


# ─────────────────────────────────────────────
# CACHED RESOURCES
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


@st.cache_resource(show_spinner=False)
def load_llm():
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _dtype  = torch.float16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL, torch_dtype=_dtype).to(_device)
    mdl.eval()
    return pipeline(
        "text2text-generation", model=mdl, tokenizer=tok,
        max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False,
        device=0 if torch.cuda.is_available() else -1
    )


@st.cache_resource(show_spinner=False)
def load_faiss():
    idx  = faiss.read_index(FAISS_INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        meta = pickle.load(f)
    return idx, meta


# ─────────────────────────────────────────────
# RAG CORE
# ─────────────────────────────────────────────
def rag_answer(query: str):
    em       = load_embedding_model()
    llm      = load_llm()
    fi, meta = load_faiss()

    qe = em.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = fi.search(qe, TOP_K)

    chunks, seen = [], set()
    for sc, idx in zip(scores[0], indices[0]):
        if idx == -1 or float(sc) < MIN_SCORE:
            continue
        c = meta[idx].copy()
        c["score"] = float(sc)
        key = (c["file_name"], c["page_number"])
        if key not in seen:
            seen.add(key)
            chunks.append(c)

    if not chunks:
        return "", [], 0.0

    t0  = time.time()
    raw = llm(build_prompt(query, chunks))[0]["generated_text"].strip()
    elapsed = time.time() - t0

    ans  = clean_answer(raw)
    srcs = [make_source(c) for c in chunks]
    return ans, srcs, elapsed


# ─────────────────────────────────────────────
# COMPONENT RENDERERS
# ─────────────────────────────────────────────
def render_header():
    st.markdown("""
    <div class="fade-up" style="
        display:flex; align-items:center; gap:1.4rem;
        padding:1.4rem 1.8rem; margin-bottom:1.2rem;
        background:linear-gradient(135deg, rgba(180,140,60,0.08) 0%, rgba(13,18,32,0.0) 100%);
        border:1px solid rgba(180,140,60,0.18);
        border-left:4px solid #b48c3c;
        border-radius:16px;
        position:relative; overflow:hidden;
    ">
        <div style="font-size:2.6rem; line-height:1; filter:drop-shadow(0 0 12px rgba(180,140,60,0.4))">🏦</div>
        <div style="flex:1">
            <h1 style="
                font-family:'Playfair Display',serif !important;
                color:#e8d5a3 !important;
                font-size:1.6rem !important;
                font-weight:700 !important;
                margin:0 0 0.2rem 0 !important;
                letter-spacing:-0.01em;
                line-height:1.2;
            ">Bank Indonesia Knowledge Hub</h1>
            <p style="
                color:#6b7d9a !important;
                font-size:0.82rem !important;
                margin:0 !important;
                letter-spacing:0.06em;
                text-transform:uppercase;
                font-weight:500;
            ">Laporan Kelembagaan TW IV 2023 &nbsp;·&nbsp; RAG-Powered &nbsp;·&nbsp; Bilingual ID / EN</p>
        </div>
        <div style="
            position:absolute; right:-20px; top:-20px;
            width:120px; height:120px;
            background:radial-gradient(circle, rgba(180,140,60,0.12) 0%, transparent 70%);
            border-radius:50%;
        "></div>
    </div>
    """, unsafe_allow_html=True)


def render_welcome():
    st.markdown("""
    <div class="fade-up" style="
        text-align:center; padding:2.5rem 2rem;
        background:linear-gradient(135deg, rgba(17,24,39,0.8), rgba(13,18,32,0.95));
        border:1px solid rgba(180,140,60,0.12);
        border-radius:16px; margin:0.5rem 0 1.5rem;
    ">
        <div style="font-size:3rem; margin-bottom:0.8rem; filter:drop-shadow(0 0 16px rgba(180,140,60,0.3))">📜</div>
        <h3 style="font-family:'Playfair Display',serif; color:#e8d5a3; font-size:1.3rem; font-weight:600; margin:0 0 0.6rem;">
            Selamat Datang di BI Knowledge Hub
        </h3>
        <p style="color:#6b7d9a; font-size:0.88rem; line-height:1.7; max-width:480px; margin:0 auto 1.2rem;">
            Tanyakan apa saja tentang <strong style="color:#b48c3c">Laporan Kelembagaan Bank Indonesia TW IV 2023</strong>.
            Jawaban langsung dari dokumen resmi, dilengkapi kutipan halaman.
        </p>
        <div style="display:flex; justify-content:center; gap:1rem; flex-wrap:wrap;">
            <span style="background:rgba(180,140,60,0.08); border:1px solid rgba(180,140,60,0.20); color:#b48c3c; padding:0.3rem 0.9rem; border-radius:20px; font-size:0.78rem; font-weight:500;">🇮🇩 Bahasa Indonesia</span>
            <span style="background:rgba(180,140,60,0.08); border:1px solid rgba(180,140,60,0.20); color:#b48c3c; padding:0.3rem 0.9rem; border-radius:20px; font-size:0.78rem; font-weight:500;">🇬🇧 English</span>
            <span style="background:rgba(30,60,120,0.15); border:1px solid rgba(30,90,200,0.20); color:#7cb0f0; padding:0.3rem 0.9rem; border-radius:20px; font-size:0.78rem; font-weight:500;">⚡ FAISS + Flan-T5</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_user_bubble(text: str):
    st.markdown(f"""
    <div class="fade-up" style="
        display:flex; justify-content:flex-end; margin:0.6rem 0;
    ">
        <div style="
            background:linear-gradient(135deg, #1a2a4a, #1e3460);
            border:1px solid rgba(60,100,200,0.30);
            border-radius:16px 16px 4px 16px;
            padding:0.75rem 1.1rem;
            max-width:75%;
            color:#dce8f8;
            font-size:0.92rem;
            line-height:1.65;
            box-shadow:0 2px 12px rgba(30,50,120,0.15);
        ">{text}</div>
    </div>
    """, unsafe_allow_html=True)


def render_answer_card(ans: str, srcs: list, elapsed: float, key_prefix: str):
    # ── Main answer ──
    if ans:
        st.markdown(f"""
        <div class="fade-up" style="
            background:linear-gradient(135deg, rgba(17,24,39,0.95), rgba(13,18,32,0.98));
            border:1px solid rgba(180,140,60,0.18);
            border-left:3px solid #b48c3c;
            border-radius:4px 16px 16px 16px;
            padding:1rem 1.3rem;
            margin:0.5rem 0;
            color:#d4dbe8;
            font-size:0.93rem;
            line-height:1.75;
            box-shadow:0 4px 20px rgba(0,0,0,0.25);
        ">{ans}</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="color:#6b7d9a; font-style:italic; font-size:0.88rem; padding:0.5rem 0;">
            ℹ️ Jawaban tidak dapat dihasilkan. Lihat kutipan sumber di bawah.
        </div>
        """, unsafe_allow_html=True)

    # ── Sources ──
    if srcs:
        with st.expander(f"📚 **{len(srcs)} sumber ditemukan** — klik untuk lihat kutipan", expanded=False):
            for i, s in enumerate(srcs):
                score_bar = int(s['score'] * 100)
                score_color = "#22c55e" if s['score'] > 0.6 else "#f59e0b" if s['score'] > 0.4 else "#94a3b8"
                snippet_safe = re.sub(r'[<>&"\'`]',
                    lambda m: {'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;','`':'&#96;'}[m.group()],
                    s["snippet"])

                st.markdown(f"""
                <div style="
                    background:rgba(13,18,32,0.7);
                    border:1px solid rgba(180,140,60,0.10);
                    border-radius:10px;
                    padding:0.9rem 1.1rem;
                    margin-bottom:0.6rem;
                ">
                    <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.6rem;">
                        <span style="color:#e8d5a3; font-weight:600; font-size:0.83rem; font-family:'DM Mono',monospace;">
                            📄 {s['file']}
                        </span>
                        <span style="
                            background:rgba(180,140,60,0.15);
                            border:1px solid rgba(180,140,60,0.30);
                            color:#b48c3c;
                            border-radius:5px;
                            padding:1px 7px;
                            font-size:0.73rem;
                            font-weight:600;
                        ">Hal. {s['page']}</span>
                        <span style="
                            margin-left:auto;
                            color:{score_color};
                            font-size:0.73rem;
                            font-weight:600;
                            font-family:'DM Mono',monospace;
                        ">relevance {score_bar}%</span>
                    </div>
                    <div style="
                        color:#8a9bb5;
                        font-size:0.82rem;
                        line-height:1.65;
                        border-left:2px solid rgba(180,140,60,0.20);
                        padding-left:0.8rem;
                        font-style:italic;
                    ">{snippet_safe}...</div>
                </div>
                """, unsafe_allow_html=True)

                fpath = os.path.join(PDF_FOLDER, s["file"])
                if os.path.exists(fpath):
                    with open(fpath, "rb") as pf:
                        st.download_button(
                            label=f"⬇ Download PDF",
                            data=pf.read(),
                            file_name=s["file"],
                            mime="application/pdf",
                            key=f"{key_prefix}_dl_{i}",
                        )

    # ── Footer ──
    st.markdown(f"""
    <div style="color:#3d4f6a; font-size:0.73rem; margin-top:0.3rem; font-family:'DM Mono',monospace; letter-spacing:0.02em;">
        ⏱ {elapsed:.2f}s &nbsp;·&nbsp; top-{len(srcs)} chunks &nbsp;·&nbsp; min score {MIN_SCORE}
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:0.3rem 0 1rem;">
        <div style="font-family:'Playfair Display',serif; color:#e8d5a3; font-size:1.1rem; font-weight:600; margin-bottom:0.2rem;">
            🏦 BI Knowledge Hub
        </div>
        <div style="color:#3d4f6a; font-size:0.73rem; text-transform:uppercase; letter-spacing:0.08em;">
            RAG Chatbot v2.0
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <p style="color:#6b7d9a; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; font-weight:600; margin-bottom:0.6rem;">
        💡 Contoh Pertanyaan
    </p>
    """, unsafe_allow_html=True)

    example_questions = [
        "Berapa cadangan devisa akhir 2023?",
        "Apa itu QRIS Antarnegara?",
        "What is Bank Indonesia's BI-Rate?",
        "Siapa Gubernur Bank Indonesia?",
        "Transformasi digital BI Q4 2023",
        "Pertumbuhan kredit perbankan 2023",
        "Kebijakan moneter Oktober 2023",
        "What is BI's vision as digital central bank?",
    ]
    for q in example_questions:
        if st.button(q, use_container_width=True, key="btn_" + q[:20]):
            st.session_state["prefill"] = q

    st.markdown("---")

    # Stats
    st.markdown("""
    <p style="color:#6b7d9a; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; font-weight:600; margin-bottom:0.6rem;">
        📊 Stats Sesi
    </p>
    """, unsafe_allow_html=True)

    n_msg = len([m for m in st.session_state.get("messages", []) if m["role"] == "user"])
    c1, c2 = st.columns(2)
    c1.metric("Pertanyaan", n_msg)
    c2.metric("Top-K", TOP_K)

    st.markdown("---")

    # Clear button
    if st.button("🗑 Bersihkan Riwayat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.markdown("""
    <div style="margin-top:1.2rem; padding:0.8rem; background:rgba(180,140,60,0.04); border:1px solid rgba(180,140,60,0.10); border-radius:10px;">
        <p style="color:#4a5a72; font-size:0.73rem; line-height:1.7; margin:0;">
            <span style="color:#6b7d9a; font-weight:600;">Model Stack</span><br>
            🔤 multilingual-mpnet<br>
            📦 FAISS IndexFlatIP<br>
            🤖 Flan-T5 (greedy)<br>
            📄 BI TW IV 2023
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# GUARD: Index check
# ─────────────────────────────────────────────
if not os.path.exists(FAISS_INDEX_PATH):
    st.error("⚠️ FAISS index tidak ditemukan. Jalankan ingestion di notebook terlebih dahulu.")
    st.stop()


# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
if "models_loaded" not in st.session_state:
    with st.status("⏳ Memuat model AI...", expanded=True) as status:
        st.write("📦 Loading embedding model...")
        load_embedding_model()
        st.write("🤖 Loading Flan-T5...")
        load_llm()
        st.write("📊 Loading FAISS index...")
        load_faiss()
        status.update(label="✅ Semua model siap!", state="complete", expanded=False)
    st.session_state["models_loaded"] = True


# ─────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────
render_header()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Welcome screen
if not st.session_state.messages:
    render_welcome()

# Render chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        render_user_bubble(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🏦"):
            render_answer_card(
                msg.get("content", ""),
                msg.get("sources", []),
                msg.get("elapsed", 0),
                key_prefix="hist_" + str(id(msg))
            )

# Input
prefill = st.session_state.pop("prefill", None)
query   = st.chat_input("Tanyakan sesuatu tentang Laporan Bank Indonesia...") or prefill

if query:
    # Show user bubble immediately
    render_user_bubble(query)
    st.session_state.messages.append({"role": "user", "content": query})

    # Generate answer
    with st.chat_message("assistant", avatar="🏦"):
        with st.spinner("🔍 Mencari dan merangkum jawaban..."):
            ans, srcs, elapsed = rag_answer(query)
        render_answer_card(ans, srcs, elapsed, key_prefix="new_" + query[:10])

    st.session_state.messages.append({
        "role":    "assistant",
        "content": ans,
        "sources": srcs,
        "elapsed": elapsed,
    })

# ── Bottom metrics bar ──
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
col1.metric("🔤 Embedding", "multilingual-mpnet")
col2.metric("📦 Vector Store", "FAISS")
col3.metric("🤖 LLM", "Flan-T5")
col4.metric("📄 Dokumen", "BI TW IV 2023")
