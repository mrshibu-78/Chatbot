"""
AI PDF Analysis Chatbot — Grok-style Streamlit UI.

Run with: streamlit run app.py
"""

import html
import json
import logging
import os
import re
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from chatbot import PDFChatbot, ChatResponse
from pdf_processor import process_pdf_files
from vector_store import create_vector_store, merge_vector_stores

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="ChatWithAi",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Premium dark theme
# ---------------------------------------------------------------------------
GROK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Syne:wght@600;700;800&display=swap');

:root {
    --bg-primary: #050508;
    --bg-secondary: #0c0c12;
    --bg-tertiary: #13131c;
    --bg-glass: rgba(18, 18, 28, 0.72);
    --bg-hover: #1c1c2a;
    --border: rgba(255, 255, 255, 0.07);
    --border-light: rgba(255, 255, 255, 0.12);
    --text-primary: #f4f4f8;
    --text-secondary: #a8a8bc;
    --text-muted: #5c5c72;
    --accent: #ffffff;
    --accent-glow: #8b7cf8;
    --accent-secondary: #5eead4;
    --gradient-1: #8b7cf8;
    --gradient-2: #5eead4;
    --gradient-3: #f472b6;
    --cite-bg: rgba(139, 124, 248, 0.06);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.stApp {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* Ambient background orbs */
.stApp::before {
    content: '';
    position: fixed;
    top: -20%;
    left: -10%;
    width: 55%;
    height: 55%;
    background: radial-gradient(circle, rgba(139,124,248,0.14) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}

.stApp::after {
    content: '';
    position: fixed;
    bottom: -15%;
    right: -10%;
    width: 50%;
    height: 50%;
    background: radial-gradient(circle, rgba(94,234,212,0.1) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}

.main, section[data-testid="stSidebar"] {
    position: relative;
    z-index: 1;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden !important;
    height: 0 !important;
}

.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

.main .block-container {
    padding-top: 0 !important;
}

/* Sidebar — glass panel */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(12,12,18,0.97) 0%, rgba(8,8,14,0.99) 100%) !important;
    border-right: 1px solid var(--border) !important;
    backdrop-filter: blur(20px) !important;
}

section[data-testid="stSidebar"] > div {
    background: transparent !important;
}

section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--border) !important;
    margin: 1rem 0 !important;
}

/* Inputs */
.stTextInput input, .stSelectbox > div > div,
[data-baseweb="select"] > div {
    background-color: var(--bg-tertiary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

.stTextInput input:focus {
    border-color: var(--border-light) !important;
    box-shadow: none !important;
}

/* Buttons */
.stButton > button {
    background: var(--bg-glass) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    backdrop-filter: blur(8px) !important;
}

.stButton > button:hover {
    background: var(--bg-hover) !important;
    border-color: rgba(139, 124, 248, 0.35) !important;
    color: var(--accent) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(139, 124, 248, 0.12) !important;
}

/* Suggestion pill buttons */
.grok-suggestions-wrap .stButton > button {
    background: linear-gradient(135deg, rgba(139,124,248,0.08), rgba(94,234,212,0.05)) !important;
    border: 1px solid rgba(139, 124, 248, 0.2) !important;
    border-radius: 20px !important;
    font-size: 0.82rem !important;
    padding: 0.5rem 1rem !important;
    color: var(--text-secondary) !important;
}

.grok-suggestions-wrap .stButton > button:hover {
    background: linear-gradient(135deg, rgba(139,124,248,0.18), rgba(94,234,212,0.1)) !important;
    border-color: rgba(139, 124, 248, 0.45) !important;
    color: var(--text-primary) !important;
    box-shadow: 0 4px 20px rgba(139, 124, 248, 0.2) !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {
    background-color: var(--accent) !important;
    color: var(--bg-primary) !important;
    border: none !important;
    font-weight: 600 !important;
}

.stButton > button[kind="primary"]:hover {
    background-color: #e0e0e0 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--bg-tertiary) !important;
    border: 1px dashed var(--border-light) !important;
    border-radius: 12px !important;
    padding: 0.5rem !important;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small {
    color: var(--text-secondary) !important;
}

/* Alerts */
.stAlert {
    background-color: var(--bg-tertiary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}

/* Download button */
.stDownloadButton > button {
    background-color: var(--bg-tertiary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* Expander */
.streamlit-expanderHeader {
    background-color: var(--bg-tertiary) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}

/* Chat input bar — glass dock */
.grok-input-dock {
    max-width: 800px;
    margin: 0 auto;
    padding: 0 1.5rem 1.5rem 1.5rem;
    position: sticky;
    bottom: 0;
    background: linear-gradient(to top, var(--bg-primary) 70%, transparent);
    z-index: 100;
}

.grok-attach-bar {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
    min-height: 32px;
}

.grok-attach-label {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-right: 4px;
}

.grok-indexing-badge {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    color: #5eead4;
    padding: 5px 12px;
    border-radius: 20px;
    background: rgba(94, 234, 212, 0.08);
    border: 1px solid rgba(94, 234, 212, 0.25);
    animation: badge-glow 2.5s ease-in-out infinite;
}

.grok-indexing-badge.indexing {
    color: #c4b5fd;
    background: rgba(139, 124, 248, 0.1);
    border-color: rgba(139, 124, 248, 0.3);
}

@keyframes badge-glow {
    0%, 100% { box-shadow: 0 0 0 rgba(94, 234, 212, 0); }
    50% { box-shadow: 0 0 12px rgba(94, 234, 212, 0.2); }
}

.stChatInput {
    background-color: transparent !important;
    border: none !important;
    padding: 0 !important;
}

.stChatInput > div {
    background: rgba(10, 10, 16, 0.6) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 28px !important;
    box-shadow: 0 4px 32px rgba(0,0,0,0.35), 0 0 0 1px rgba(255,255,255,0.04) inset !important;
    transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
}

.stChatInput > div:focus-within {
    border-color: rgba(139, 124, 248, 0.4) !important;
    box-shadow: 0 4px 32px rgba(139, 124, 248, 0.12), 0 0 0 1px rgba(139,124,248,0.1) inset !important;
}

.stChatInput textarea {
    color: var(--text-primary) !important;
    background: transparent !important;
    font-size: 0.95rem !important;
}

.stChatInput textarea::placeholder {
    color: var(--text-muted) !important;
}

.stChatInput button {
    background: linear-gradient(135deg, #8b7cf8, #6d5ce8) !important;
    color: white !important;
    border-radius: 50% !important;
    box-shadow: 0 4px 14px rgba(139, 124, 248, 0.4) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}

.stChatInput button:hover {
    transform: scale(1.05) !important;
    box-shadow: 0 6px 20px rgba(139, 124, 248, 0.5) !important;
}

.stChatInput button:disabled {
    opacity: 0.35 !important;
}

/* Native chat messages */
[data-testid="stChatMessage"] {
    background-color: transparent !important;
    border: none !important;
    padding: 0.75rem 0 !important;
}

[data-testid="stChatMessage"][data-testid*="user"],
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background-color: transparent !important;
}

[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"] {
    background: linear-gradient(135deg, #2a2a3a, #1a1a28) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
}

[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
    background: linear-gradient(135deg, #8b7cf8, #5eead4) !important;
    color: #050508 !important;
    border: none !important;
    box-shadow: 0 4px 14px rgba(139, 124, 248, 0.35) !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px 16px 4px 16px !important;
    padding: 12px 16px !important;
    margin-left: 4px !important;
}

[data-testid="stChatMessage"] .stMarkdown {
    color: var(--text-primary) !important;
}

[data-testid="stChatMessage"] .stMarkdown p {
    line-height: 1.65 !important;
    font-size: 0.95rem !important;
}

/* Custom components */
.grok-logo {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.5rem 0 1.5rem 0;
}

.grok-logo-icon {
    width: 32px;
    height: 32px;
    background: linear-gradient(135deg, #8b7cf8 0%, #5eead4 100%);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 800;
    color: #050508;
    box-shadow: 0 4px 16px rgba(139, 124, 248, 0.4);
    animation: logo-float 4s ease-in-out infinite;
}

@keyframes logo-float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-3px); }
}

.grok-logo-text {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.25rem;
    font-weight: 800;
    background: linear-gradient(135deg, #f4f4f8 30%, #a8a8bc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.03em;
}

.grok-sidebar-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted) !important;
    margin-bottom: 0.5rem;
}

.grok-status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 8px;
}

.grok-status-ready { background: #4ade80; }
.grok-status-pending { background: #fbbf24; }

.grok-file-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(139, 124, 248, 0.08);
    border: 1px solid rgba(139, 124, 248, 0.2);
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 0.78rem;
    font-weight: 500;
    color: #c4b5fd;
    margin: 3px 4px 3px 0;
    transition: all 0.2s ease;
}

.grok-file-chip:hover {
    background: rgba(139, 124, 248, 0.14);
    border-color: rgba(139, 124, 248, 0.35);
}

.grok-welcome {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 52vh;
    text-align: center;
    padding: 2.5rem 2rem;
    animation: fade-up 0.7s ease-out;
}

@keyframes fade-up {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.grok-welcome-icon {
    width: 80px;
    height: 80px;
    background: linear-gradient(135deg, #8b7cf8 0%, #5eead4 50%, #f472b6 100%);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 32px;
    font-weight: 800;
    color: #050508;
    margin-bottom: 2rem;
    box-shadow: 0 8px 40px rgba(139, 124, 248, 0.35), 0 0 60px rgba(94, 234, 212, 0.15);
    animation: icon-pulse 3s ease-in-out infinite;
}

@keyframes icon-pulse {
    0%, 100% { box-shadow: 0 8px 40px rgba(139,124,248,0.35), 0 0 60px rgba(94,234,212,0.15); }
    50% { box-shadow: 0 12px 50px rgba(139,124,248,0.5), 0 0 80px rgba(94,234,212,0.25); }
}

.grok-welcome h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #f4f4f8 0%, #c4b5fd 50%, #5eead4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.75rem 0;
    letter-spacing: -0.04em;
    line-height: 1.15;
}

.grok-welcome p {
    font-size: 1.05rem;
    color: var(--text-secondary);
    margin: 0;
    max-width: 460px;
    line-height: 1.7;
}

.grok-welcome-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 1rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.grok-chat-wrap {
    max-width: 800px;
    margin: 0 auto;
    padding: 1rem 1.5rem 0 1.5rem;
}

.grok-topbar {
    max-width: 800px;
    margin: 1rem auto 0.5rem auto;
    padding: 1rem 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--bg-glass);
    border: 1px solid var(--border);
    border-radius: 16px;
    backdrop-filter: blur(16px);
    box-shadow: 0 4px 24px rgba(0,0,0,0.2);
}

.grok-topbar-title {
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--text-muted);
}

.grok-topbar-docs {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}

.grok-citation {
    background: var(--cite-bg);
    border: 1px solid rgba(139, 124, 248, 0.15);
    border-left: 3px solid #8b7cf8;
    border-radius: 12px;
    padding: 0.85rem 1.1rem;
    margin: 0.5rem 0;
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.55;
    transition: border-color 0.2s ease;
}

.grok-citation:hover {
    border-color: rgba(139, 124, 248, 0.3);
    background: rgba(139, 124, 248, 0.09);
}

.grok-citation strong {
    color: var(--text-primary);
}

.grok-citation em {
    color: var(--text-muted);
    font-style: normal;
}

.grok-sources-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin: 0.75rem 0 0.4rem 0;
}

.grok-thinking {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--text-muted);
    font-size: 0.85rem;
    padding: 0.5rem 0;
}

.grok-dot {
    width: 6px;
    height: 6px;
    background: var(--text-muted);
    border-radius: 50%;
    animation: grok-pulse 1.4s infinite ease-in-out;
}

.grok-dot:nth-child(2) { animation-delay: 0.2s; }
.grok-dot:nth-child(3) { animation-delay: 0.4s; }

@keyframes grok-pulse {
    0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); }
    40% { opacity: 1; transform: scale(1); }
}

.grok-suggestions-wrap {
    max-width: 680px;
    margin: 2rem auto 0 auto;
    padding: 0 1rem;
    animation: fade-up 0.9s ease-out 0.2s both;
}

.grok-divider {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 1.5rem 0 1rem 0;
    color: var(--text-muted);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

.grok-divider::before, .grok-divider::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-light), transparent);
}

/* Spinner */
.stSpinner > div {
    border-top-color: var(--accent) !important;
}

[data-testid="stSpinner"] {
    color: var(--text-secondary) !important;
}
</style>
"""
st.markdown(GROK_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    default_provider = os.getenv("AI_PROVIDER", "gemini").lower()
    if default_provider not in ("gemini", "openai"):
        default_provider = "gemini"

    default_key = (
        os.getenv("GEMINI_API_KEY", "")
        if default_provider == "gemini"
        else os.getenv("OPENAI_API_KEY", "")
    )

    defaults = {
        "vector_store": None,
        "chatbot": None,
        "processed_files": [],
        "chat_display": [],
        "documents_ready": False,
        "provider": default_provider,
        "api_key": default_key,
        "summary": None,
        "pending_question": None,
        "indexing": False,
        "upload_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

SUGGESTIONS_NO_DOCS = [
    "Upload a PDF to get started",
    "Supports multiple documents",
    "Then ask anything you want",
]

SUGGESTIONS_READY = [
    "Summarize this document",
    "What are the key findings?",
    "Explain the main topic simply",
    "What is artificial intelligence?",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def render_grok_logo(compact: bool = False) -> None:
    size = "28px" if compact else "32px"
    font = "12px" if compact else "14px"
    text_size = "1rem" if compact else "1.25rem"
    st.markdown(
        f"""
        <div class="grok-logo">
            <div class="grok-logo-icon" style="width:{size};height:{size};font-size:{font};">◆</div>
            <span class="grok-logo-text" style="font-size:{text_size};">ChatWithAi</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_message_html(text: str) -> str:
    """Light markdown-ish formatting for assistant messages."""
    safe = html.escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"^[-•] (.+)$", r"• \1", safe, flags=re.MULTILINE)
    safe = safe.replace("\n", "<br>")
    return safe


def render_citations(sources) -> None:
    if not sources:
        return
    st.markdown('<div class="grok-sources-label">Sources</div>', unsafe_allow_html=True)
    for src in sources:
        st.markdown(
            f"""
            <div class="grok-citation">
                <strong>{html.escape(src.source)}</strong>
                &nbsp;·&nbsp; Page {src.page}
                &nbsp;·&nbsp; {src.relevance_score:.0%} match
                <br><em>"{html.escape(src.excerpt)}"</em>
            </div>
            """,
            unsafe_allow_html=True,
        )


def process_uploaded_pdfs(uploaded_files, api_key: str, provider: str) -> None:
    file_data = [(f.name, f.read()) for f in uploaded_files]

    with st.spinner("Reading your documents..."):
        chunks = process_pdf_files(file_data)

    with st.spinner("Building knowledge index..."):
        if st.session_state.vector_store is None:
            st.session_state.vector_store = create_vector_store(
                chunks, api_key, provider=provider
            )
        else:
            st.session_state.vector_store = merge_vector_stores(
                st.session_state.vector_store,
                chunks,
                api_key,
                provider=provider,
            )

    st.session_state.chatbot = PDFChatbot(
        vector_store=st.session_state.vector_store,
        api_key=api_key,
        provider=provider,
    )
    st.session_state.processed_files = list(
        {f.name for f in uploaded_files} | set(st.session_state.processed_files)
    )
    st.session_state.documents_ready = True
    if not st.session_state.chat_display:
        st.session_state.summary = None
    logger.info("Indexed %d file(s), %d chunks.", len(uploaded_files), len(chunks))


def handle_question(question: str) -> None:
    st.session_state.chat_display.append({"role": "user", "content": question})

    with st.spinner("Thinking..."):
        response: ChatResponse = st.session_state.chatbot.ask(question)

    st.session_state.chat_display.append(
        {
            "role": "assistant",
            "content": response.answer,
            "sources": response.sources,
        }
    )


def _json_safe(value):
    """Convert numpy scalars and other non-JSON types to native Python."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    if isinstance(value, float):
        return float(value)
    return value


def build_chat_export() -> str:
    history = (
        st.session_state.chatbot.get_history_for_export()
        if st.session_state.chatbot
        else st.session_state.chat_display
    )
    payload = _json_safe(
        {
            "exported_at": datetime.now().isoformat(),
            "documents": st.session_state.processed_files,
            "messages": history,
        }
    )
    return json.dumps(payload, indent=2, ensure_ascii=False)


def render_file_chips() -> None:
    """Show indexed documents as inline chips."""
    if not st.session_state.processed_files:
        return
    chips = "".join(
        f'<span class="grok-file-chip">◈ {html.escape(f)}</span>'
        for f in st.session_state.processed_files
    )
    st.markdown(
        f'<div class="grok-attach-bar">{chips}</div>',
        unsafe_allow_html=True,
    )


def handle_chatbar_upload(uploaded_files) -> None:
    """Auto-index PDFs attached from the chat input bar."""
    if not uploaded_files:
        return

    already_indexed = set(st.session_state.processed_files)
    new_files = [f for f in uploaded_files if f.name not in already_indexed]
    if not new_files:
        return

    api_key = st.session_state.api_key
    provider = st.session_state.provider
    key_label = "Gemini" if provider == "gemini" else "OpenAI"

    if not api_key:
        st.session_state.upload_error = f"Add your {key_label} API key in Settings (sidebar)."
        return

    st.session_state.upload_error = None
    st.session_state.indexing = True
    try:
        process_uploaded_pdfs(new_files, api_key, provider)
        st.session_state.indexing = False
        st.rerun()
    except ValueError as exc:
        st.session_state.indexing = False
        st.session_state.upload_error = str(exc)
    except Exception as exc:
        st.session_state.indexing = False
        logger.exception("PDF processing failed.")
        st.session_state.upload_error = f"Failed to index: {exc}"


def render_chat_input_bar() -> tuple[str | None, list | None]:
    """
    Single Grok-style chat bar with built-in PDF attach.
    Returns (question_text, uploaded_files).
    """
    st.markdown('<div class="grok-input-dock">', unsafe_allow_html=True)

    render_file_chips()

    if st.session_state.get("indexing"):
        st.markdown(
            '<span class="grok-indexing-badge indexing">◌ Indexing...</span>',
            unsafe_allow_html=True,
        )
    elif st.session_state.documents_ready:
        st.markdown(
            '<span class="grok-indexing-badge">● Ready to chat</span>',
            unsafe_allow_html=True,
        )

    if st.session_state.get("upload_error"):
        st.caption(f"⚠ {st.session_state.upload_error}")

    placeholder = (
        "Ask anything — about your documents or any topic..."
        if st.session_state.documents_ready
        else "Attach a PDF or ask anything..."
    )

    result = st.chat_input(
        placeholder,
        accept_file="multiple",
        file_type=["pdf"],
        key="chatbar_input",
    )

    st.markdown("</div>", unsafe_allow_html=True)

    if result is None:
        return None, None

    if isinstance(result, str):
        return result.strip() or None, None

    question = (result.text or "").strip() or None
    files = result.files if result.files else None
    return question, files


# ---------------------------------------------------------------------------
# Sidebar — settings only (Grok-style)
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        render_grok_logo()

        if st.button("✦  New Chat", use_container_width=True):
            if st.session_state.chatbot:
                st.session_state.chatbot.clear_history()
            st.session_state.chat_display = []
            st.session_state.summary = None
            st.rerun()

        st.divider()

        with st.expander("⚙ Settings", expanded=not st.session_state.api_key):
            provider = st.selectbox(
                "AI Provider",
                options=["gemini", "openai"],
                index=0 if st.session_state.provider == "gemini" else 1,
            )
            st.session_state.provider = provider

            key_label = "Gemini API Key" if provider == "gemini" else "OpenAI API Key"
            api_key = st.text_input(
                key_label,
                value=st.session_state.api_key,
                type="password",
                placeholder=key_label,
            )
            st.session_state.api_key = api_key

        if st.session_state.documents_ready:
            st.divider()
            if st.button("📝 Summarize Documents", use_container_width=True):
                with st.spinner("Summarizing..."):
                    try:
                        st.session_state.summary = st.session_state.chatbot.summarize()
                        st.rerun()
                    except Exception as exc:
                        logger.exception("Summary failed.")
                        st.error(str(exc))

            if st.session_state.chat_display:
                st.download_button(
                    "💾 Export Chat",
                    data=build_chat_export(),
                    file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True,
                )


# ---------------------------------------------------------------------------
# Main chat — Grok layout
# ---------------------------------------------------------------------------
def render_welcome() -> None:
    if st.session_state.documents_ready:
        subtitle = (
            "Your documents are indexed. Ask about your files, or anything else — I'm here to help."
        )
        suggestions = SUGGESTIONS_READY
    else:
        subtitle = "Attach a PDF in the chat bar below, then ask about your documents or any topic."
        suggestions = SUGGESTIONS_NO_DOCS

    st.markdown(
        f"""
        <div class="grok-welcome">
            <div class="grok-welcome-icon">◆</div>
            <h1>What do you want to know?</h1>
            <p>{subtitle}</p>
            <span class="grok-welcome-sub">Powered by RAG · Gemini · FAISS</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.documents_ready:
        st.markdown(
            '<div class="grok-suggestions-wrap"><div class="grok-divider">Try asking</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(len(suggestions))
        for col, suggestion in zip(cols, suggestions):
            with col:
                if st.button(suggestion, use_container_width=True, key=f"sug_{suggestion}"):
                    st.session_state.pending_question = suggestion
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


def render_chat_messages() -> None:
    for i, msg in enumerate(st.session_state.chat_display):
        role = msg["role"]
        content = msg["content"]

        with st.chat_message(role):
            if role == "assistant":
                st.markdown(format_message_html(content), unsafe_allow_html=True)
                if msg.get("sources"):
                    render_citations(msg["sources"])
            else:
                st.markdown(content)

    if st.session_state.summary and not st.session_state.chat_display:
        with st.chat_message("assistant"):
            st.markdown("**Document Summary**")
            st.markdown(format_message_html(st.session_state.summary), unsafe_allow_html=True)


def render_chat() -> None:
    # Minimal top bar with logo + doc count
    doc_count = len(st.session_state.processed_files)
    if st.session_state.documents_ready:
        doc_hint = (
            f'<span class="grok-file-chip">◈ {doc_count} PDF'
            f'{"s" if doc_count != 1 else ""} ready</span>'
        )
    else:
        doc_hint = '<span class="grok-topbar-title">Drop a PDF below to start</span>'

    st.markdown(
        f"""
        <div class="grok-topbar">
            <div class="grok-logo" style="padding:0;">
                <div class="grok-logo-icon" style="width:30px;height:30px;font-size:12px;">◆</div>
                <span class="grok-logo-text" style="font-size:1.05rem;">ChatWithAi</span>
            </div>
            <div class="grok-topbar-docs">{doc_hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="grok-chat-wrap">', unsafe_allow_html=True)

    if not st.session_state.chat_display and not st.session_state.summary:
        render_welcome()
    else:
        render_chat_messages()

    st.markdown("</div>", unsafe_allow_html=True)

    # Handle suggestion chip
    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None
        if st.session_state.documents_ready:
            try:
                handle_question(question)
                st.rerun()
            except Exception as exc:
                logger.exception("Question failed.")
                st.error(str(exc))

    question, uploaded_files = render_chat_input_bar()

    if question and uploaded_files:
        st.session_state.pending_question = question

    if uploaded_files:
        handle_chatbar_upload(uploaded_files)

    if question and not uploaded_files:
        if not st.session_state.documents_ready:
            st.session_state.upload_error = "Attach and index a PDF first, then ask your question."
            st.rerun()
        try:
            handle_question(question)
            st.rerun()
        except Exception as exc:
            logger.exception("Question failed.")
            st.error(str(exc))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()