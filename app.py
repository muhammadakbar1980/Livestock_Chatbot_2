"""
app.py  -  Punjab Livestock Rehnuma | پنجاب لائیو سٹاک رہنما
RAG chatbot: FAISS (cosine) + FastEmbed (multilingual) + Groq LLM + Streamlit UI
"""

import os
import json

import numpy as np
import faiss
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))   # folder that contains app.py
INDEX_DIR_NAME = "faiss_index"
APP_NAME_EN = "Punjab Livestock Rehnuma"
APP_NAME_UR = "پنجاب لائیو سٹاک رہنما"
HELPLINE = "0800-09211"

# Free Groq models (gpt-oss family). First item is the default.
MODELS = {
    "GPT-OSS 120B (best quality)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (fastest)": "openai/gpt-oss-20b",
}

LANG_OPTIONS = {
    "English + اردو (both)": "both",
    "Same as my question": "auto",
    "English only": "en",
    "صرف اردو (Urdu only)": "ur",
}

SAMPLE_QUESTIONS = [
    "Who is eligible for the CM Punjab Livestock Card?",
    "When should FMD vaccination be done?",
    "گائے میں گرمی کی علامات کیا ہیں؟",
    "ہیلپ لائن نمبر کیا ہے؟",
]

st.set_page_config(
    page_title=f"{APP_NAME_EN} | Livestock Assistant",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');

:root {
  --green-900: #0b3d2e;
  --green-700: #0f6b4f;
  --green-500: #18a06f;
  --gold: #e0b44c;
  --ink: #1d2a24;
  --muted: #5f6f68;
  --card: #ffffff;
  --line: #e3ebe7;
}

html, body, [class*="css"], .stMarkdown, .stChatMessage, textarea, input, button {
  font-family: 'Inter', 'Noto Nastaliq Urdu', sans-serif;
}

.block-container { max-width: 980px; padding-top: 1.6rem; padding-bottom: 6rem; }

/* Header banner */
.hero {
  background: linear-gradient(120deg, var(--green-900) 0%, var(--green-700) 55%, var(--green-500) 100%);
  color: #fff; border-radius: 18px; padding: 26px 30px; margin-bottom: 22px;
  box-shadow: 0 10px 30px rgba(11, 61, 46, 0.18); position: relative; overflow: hidden;
}
.hero:after {
  content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
  border-radius: 50%; background: rgba(255,255,255,0.07);
}
.hero-top { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
.hero-icon {
  font-size: 34px; background: rgba(255,255,255,0.14); width: 64px; height: 64px;
  border-radius: 16px; display: flex; align-items: center; justify-content: center;
}
.hero h1 { font-size: 1.75rem; font-weight: 700; margin: 0; color: #fff; line-height: 1.2; }
.hero .urdu { font-family: 'Noto Nastaliq Urdu', serif; font-size: 1.25rem; line-height: 2.1; color: #f3e3b5; }
.hero p.sub { margin: 10px 0 0 0; color: rgba(255,255,255,0.88); font-size: 0.97rem; }
.badges { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
  background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.22);
  padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; color: #fff;
}

/* Section labels */
.section-label {
  font-size: 0.78rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
  color: var(--muted); margin: 6px 0 10px 2px;
}

/* Suggested question buttons */
div[data-testid="stButton"] > button {
  border-radius: 12px; border: 1px solid var(--line); background: var(--card);
  color: var(--ink); padding: 0.7rem 0.9rem; text-align: left; width: 100%;
  transition: all .15s ease; line-height: 1.8;
}
div[data-testid="stButton"] > button:hover {
  border-color: var(--green-500); color: var(--green-700);
  box-shadow: 0 4px 14px rgba(24,160,111,0.12);
}

/* Chat messages: auto right-to-left for Urdu paragraphs */
[data-testid="stChatMessage"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 0.9rem 1.1rem; margin-bottom: 0.8rem;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3, [data-testid="stChatMessage"] h4 {
  unicode-bidi: plaintext; text-align: start; line-height: 1.95;
}

/* Source cards */
.src {
  border-left: 3px solid var(--green-500); background: #f6faf8; border-radius: 8px;
  padding: 8px 12px; margin: 6px 0; font-size: 0.86rem; color: var(--ink);
}
.src b { color: var(--green-700); }
.src .score { float: right; color: var(--muted); font-size: 0.78rem; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #f4f8f6; border-right: 1px solid var(--line); }
.side-card {
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  padding: 12px 14px; margin-bottom: 12px; font-size: 0.88rem;
}
.side-card .big { font-size: 1.15rem; font-weight: 700; color: var(--green-700); }

.footer { text-align: center; color: var(--muted); font-size: 0.78rem; margin-top: 28px; }
#MainMenu, footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Loading (cached once per server)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading knowledge base...")
def load_knowledge_base(index_dir: str):
    with open(os.path.join(index_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    with open(os.path.join(index_dir, "chunks.json"), encoding="utf-8") as f:
        chunks = json.load(f)
    index = faiss.read_index(os.path.join(index_dir, "index.faiss"))
    return index, chunks, config


@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def load_embedder(model_name: str):
    return TextEmbedding(model_name=model_name)


def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("GROQ_API_KEY", "")


# ------------------------------------------------------------------
# RAG helpers
# ------------------------------------------------------------------
def retrieve(question: str, k: int, min_score: float = 0.20):
    embedder = load_embedder(CONFIG["model_name"])
    q = np.array(list(embedder.embed([question])), dtype="float32")
    faiss.normalize_L2(q)
    scores, ids = INDEX.search(q, k)
    hits = []
    for score, i in zip(scores[0], ids[0]):
        if i == -1 or score < min_score:
            continue
        hits.append({**CHUNKS[i], "score": float(score)})
    return hits


def language_rule(mode: str) -> str:
    if mode == "en":
        return "Write the answer in clear, simple English only."
    if mode == "ur":
        return "Write the answer in simple Urdu only (Urdu script)."
    if mode == "auto":
        return ("Reply in the same language as the user's question. "
                "If the question is in Urdu or Roman Urdu, reply in Urdu script.")
    return ("Give the answer twice: first under the heading '**English**', "
            "then the same answer under the heading '**اردو**' in simple Urdu script.")


def build_messages(question, hits, history, lang_mode):
    context = "\n\n".join(
        f"[Source {n}: {h['source']}" + (f", page {h['page']}" if h["page"] else "") + f"]\n{h['text']}"
        for n, h in enumerate(hits, 1)
    ) or "NO RELEVANT CONTEXT FOUND."

    system = f"""You are "{APP_NAME_EN}" ({APP_NAME_UR}), the official-style assistant of the
Livestock & Dairy Development Department, Punjab. You help livestock farmers and citizens.

RULES:
1. Answer ONLY from the CONTEXT below. Do not invent fees, dates, phone numbers, doses or eligibility rules.
2. If the context does not contain the answer, say so politely and advise calling the
   Livestock Helpline ({HELPLINE}, "One Punjab, One Helpline", 24/7) or visiting the nearest
   government veterinary hospital.
3. For animal disease or treatment questions, give the guidance from the context and always
   advise consulting a veterinary doctor before giving medicines.
4. Be practical and short: use short paragraphs or bullet points. Farmers should understand easily.
5. {language_rule(lang_mode)}

CONTEXT:
{context}"""

    messages = [{"role": "system", "content": system}]
    for m in history[-6:]:                      # short memory for follow-up questions
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": question})
    return messages


def stream_answer(client, model_id, messages):
    stream = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=0.2,
        max_completion_tokens=1500,
        stream=True,
        extra_body={"reasoning_effort": "low", "include_reasoning": False},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def render_sources(hits):
    if not hits:
        st.caption("No matching passage found in the documents.")
        return
    with st.expander(f"📚 Sources used ({len(hits)})"):
        for h in hits:
            page = f" · page {h['page']}" if h["page"] else ""
            preview = h["text"][:260].replace("\n", " ") + ("…" if len(h["text"]) > 260 else "")
            st.markdown(
                f"<div class='src'><span class='score'>match {h['score']:.2f}</span>"
                f"<b>{h['source']}</b>{page}<br>{preview}</div>",
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
def find_index_dir():
    """Find the folder holding index.faiss + chunks.json + config.json.
    Works if app.py is in a sub-folder, if the zip was extracted into a nested
    faiss_index/faiss_index folder, or if the 3 files were uploaded to the repo root."""
    needed = ("index.faiss", "chunks.json", "config.json")
    candidates = [os.path.join(APP_DIR, INDEX_DIR_NAME), APP_DIR,
                  os.path.join(os.getcwd(), INDEX_DIR_NAME), os.getcwd()]
    for root in (APP_DIR, os.getcwd()):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            if "index.faiss" in filenames:
                candidates.append(dirpath)
    for c in candidates:
        if all(os.path.isfile(os.path.join(c, f)) for f in needed):
            return c
    return None


@st.cache_resource(show_spinner="First start: building the knowledge base from your documents (about 1 minute)...")
def build_index_from_documents():
    """If no faiss_index was uploaded, build it here from the PDF/DOCX files in the repo."""
    import ingest                                      # ingest.py must be in the repo
    data_dir = os.path.join(APP_DIR, "Data")
    if not os.path.isdir(data_dir):
        data_dir = APP_DIR                             # documents uploaded next to app.py
    docs = ingest.load_documents(data_dir)
    if not docs:
        return None
    records = ingest.make_chunks(docs, ingest.CHUNK_SIZE, ingest.CHUNK_OVERLAP)
    out_dir = os.path.join(APP_DIR, INDEX_DIR_NAME)
    ingest.build_index(records, ingest.MODEL_NAME, out_dir)
    return out_dir


INDEX_DIR = find_index_dir()
if INDEX_DIR is None:
    try:
        INDEX_DIR = build_index_from_documents()
    except Exception as e:
        st.error(f"Could not build the knowledge base: {e}")
        INDEX_DIR = None
if INDEX_DIR is None:
    st.error("Knowledge base not found. Upload a **faiss_index/** folder, or your PDF/Word "
             "documents (next to app.py or in a **Data/** folder) together with ingest.py.")
    with st.expander("Files the app can see (for troubleshooting)"):
        seen = []
        for dirpath, dirnames, filenames in os.walk(APP_DIR):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for f in filenames:
                seen.append(os.path.relpath(os.path.join(dirpath, f), APP_DIR))
        st.code("\n".join(sorted(seen)) or "(no files)")
    st.stop()

INDEX, CHUNKS, CONFIG = load_knowledge_base(INDEX_DIR)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 🐄 {APP_NAME_EN}")
    st.markdown(f"<div style='font-family:Noto Nastaliq Urdu;font-size:1.05rem;line-height:2'>"
                f"{APP_NAME_UR}</div>", unsafe_allow_html=True)
    st.divider()

    lang_label = st.radio("Answer language / جواب کی زبان", list(LANG_OPTIONS.keys()), index=0)
    model_label = st.selectbox("AI model", list(MODELS.keys()), index=0)
    top_k = st.slider("Passages to search", 2, 8, 4,
                      help="How many matching document passages are given to the AI.")
    show_sources = st.toggle("Show sources", value=True)

    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password",
                                help="Add GROQ_API_KEY in Streamlit secrets to hide this box.")

    if st.button("🗑️  Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        f"<div class='side-card'>📞 <b>Livestock Helpline (24/7)</b><br>"
        f"<span class='big'>{HELPLINE}</span><br>One Punjab, One Helpline</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='side-card'>📂 <b>Knowledge base</b><br>"
        f"{len(CONFIG.get('sources', []))} documents · {CONFIG['num_vectors']} passages</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <div class="hero-top">
    <div class="hero-icon">🐄</div>
    <div>
      <h1>{APP_NAME_EN}</h1>
      <div class="urdu">{APP_NAME_UR}</div>
    </div>
  </div>
  <p class="sub">Ask about livestock services, the Livestock Card, vaccination, animal health,
  breeding and helpline support. Answers come from official department documents.</p>
  <div class="badges">
    <span class="badge">💬 English &amp; اردو</span>
    <span class="badge">📚 Document-based answers</span>
    <span class="badge">⚡ Powered by Groq</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Welcome / suggested questions
# ------------------------------------------------------------------
typed = st.chat_input("Type your question in English or Urdu…  /  اپنا سوال لکھیں")
question = typed or st.session_state.pending
st.session_state.pending = None

if not st.session_state.messages and not question:
    st.markdown("<div class='section-label'>Try a question · سوال آزمائیں</div>",
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if cols[i % 2].button(q, key=f"sample_{i}"):
            st.session_state.pending = q
            st.rerun()

# ------------------------------------------------------------------
# Chat history
# ------------------------------------------------------------------
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍🌾" if m["role"] == "user" else "🐄"):
        st.markdown(m["content"])
        if m["role"] == "assistant" and show_sources and m.get("sources") is not None:
            render_sources(m["sources"])

# ------------------------------------------------------------------
# New question
# ------------------------------------------------------------------
if question:
    if not api_key:
        st.warning("Please add your Groq API key (sidebar or Streamlit secrets).")
        st.stop()

    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🌾"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🐄"):
        try:
            # short follow-ups ("and the fee?") also use the previous question for search
            search_q = question
            if len(question.split()) < 5 and history:
                prev = [m["content"] for m in history if m["role"] == "user"]
                if prev:
                    search_q = prev[-1] + " " + question

            with st.spinner("Searching documents…"):
                hits = retrieve(search_q, top_k)

            client = Groq(api_key=api_key)
            messages = build_messages(question, hits, history, LANG_OPTIONS[lang_label])
            answer = st.write_stream(stream_answer(client, MODELS[model_label], messages))
            if show_sources:
                render_sources(hits)
        except Exception as e:
            answer = f"⚠️ Sorry, something went wrong: {e}"
            hits = []
            st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": hits})

st.markdown(
    "<div class='footer'>Information is for guidance only. For emergencies call the Livestock "
    f"Helpline {HELPLINE} or contact your nearest government veterinary hospital.</div>",
    unsafe_allow_html=True,
)
