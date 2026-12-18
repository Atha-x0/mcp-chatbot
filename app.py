import asyncio
import shutil
import sys
import threading
from pathlib import Path
import streamlit as st

# Ensure Render Secret Files (/etc/secrets/secrets.toml or ./secrets.toml) are copied to .streamlit/secrets.toml
_streamlit_secrets = Path(".streamlit/secrets.toml")
if not _streamlit_secrets.exists():
    for _src in (Path("/etc/secrets/secrets.toml"), Path("secrets.toml")):
        if _src.exists():
            _streamlit_secrets.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_src, _streamlit_secrets)
            break
from langchain_core.messages import AIMessage, HumanMessage

from chatbot.auth import hash_user_id, is_thread_owned_by, make_thread_id
from chatbot.config import get_settings
from chatbot.graph import build_graph
from chatbot.llm import build_llm
from chatbot.mcp_client import load_tools
from chatbot.storage import (
    check_and_increment_daily_limit,
    create_checkpointer,
    delete_user_thread,
    list_user_threads_with_titles,
)

@st.cache_resource
def get_async_loop():
    """Create a single persistent background event loop across Streamlit reruns."""
    loop = asyncio.SelectorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop


def run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, get_async_loop()).result()


@st.cache_resource
def get_runtime():
    """Initialize checkpointer, MCP tools, and compiled graph once per process."""
    async def _init():
        checkpointer, resource = await create_checkpointer()
        tools = await load_tools()
        llm = build_llm()
        graph = build_graph(llm, tools, checkpointer=checkpointer)
        return checkpointer, graph, resource

    return run_async(_init())


def get_current_user_hash() -> str | None:
    """Return user hash from st.user if OAuth is configured, else local dev user."""
    has_auth_secrets = False
    try:
        has_auth_secrets = "auth" in st.secrets
    except Exception:
        has_auth_secrets = False

    if has_auth_secrets:
        if not st.user.is_logged_in:
            return None
        ident = getattr(st.user, "email", None) or getattr(st.user, "sub", None) or "google-user"
        return hash_user_id(ident)

    return hash_user_id("local-dev-user")


def get_current_user_display() -> tuple[str, bool]:
    """Return (display_name, is_oauth_logged_in)."""
    try:
        user_obj = getattr(st, "user", None)
        if user_obj is not None and getattr(user_obj, "is_logged_in", False):
            name = getattr(user_obj, "name", None) or getattr(user_obj, "email", None) or "Google User"
            return name, True
    except Exception:
        pass
    return "Local Dev User", False


def format_history(messages) -> list[dict]:
    """Filter to only human messages and non-empty AI replies for display."""
    formatted = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            formatted.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage) and msg.content:
            formatted.append({"role": "assistant", "content": str(msg.content)})
    return formatted


def inject_claude_css():
    st.markdown(
        """
        <style>
        @keyframes auroraFlow {
            0% { background-position: 0% 0%, 100% 0%, 50% 50%; }
            50% { background-position: 40% 20%, 60% 10%, 50% 60%; }
            100% { background-position: 0% 0%, 100% 0%, 50% 50%; }
        }
        @keyframes orbPulse {
            0%, 100% { transform: scale(1) rotate(0deg); filter: hue-rotate(0deg) saturate(1.2); }
            50% { transform: scale(1.06) rotate(180deg); filter: hue-rotate(35deg) saturate(1.4); }
        }
        /* Animated deep dark aurora background */
        .stApp {
            background-color: #07080D;
            background-image:
                radial-gradient(circle at 25% 10%, rgba(124, 58, 237, 0.28) 0%, transparent 45%),
                radial-gradient(circle at 75% 15%, rgba(37, 99, 235, 0.24) 0%, transparent 45%),
                radial-gradient(circle at 50% 90%, rgba(14, 116, 144, 0.16) 0%, transparent 50%);
            background-size: 140% 140%;
            animation: auroraFlow 14s ease-in-out infinite;
            color: #F3F4F6;
        }
        section[data-testid="stSidebar"] {
            background-color: rgba(11, 13, 20, 0.92);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(12px);
        }
        /* Center main reading column */
        .block-container {
            max-width: 820px;
            padding-top: 2rem;
            padding-bottom: 5rem;
        }
        /* Animated iridescent orb */
        .motion-orb {
            width: 84px;
            height: 84px;
            margin: 0 auto 18px auto;
            border-radius: 50%;
            background: conic-gradient(from 0deg, #7C3AED, #2563EB, #06B6D4, #EC4899, #7C3AED);
            box-shadow: 0 0 36px rgba(124, 58, 237, 0.45), inset 0 0 20px rgba(255, 255, 255, 0.35);
            animation: orbPulse 8s ease-in-out infinite;
        }
        /* Greeting */
        .claude-greeting {
            text-align: center;
            margin: 36px 0 24px 0;
        }
        .claude-greeting h1 {
            font-weight: 700;
            font-size: 2.25rem;
            color: #FFFFFF;
            margin-bottom: 6px;
            letter-spacing: -0.02em;
        }
        .claude-greeting .user-accent {
            background: linear-gradient(90deg, #A78BFA, #60A5FA);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .claude-greeting p {
            color: #9CA3AF;
            font-size: 0.95rem;
        }
        .claude-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.75rem;
            background: rgba(255, 255, 255, 0.06);
            color: #C4B5FD;
            border: 1px solid rgba(255, 255, 255, 0.12);
            margin-bottom: 14px;
        }
        /* Chat messages */
        div[data-testid="stChatMessage"] {
            background: rgba(24, 24, 32, 0.78);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 14px 18px;
            margin-bottom: 12px;
            backdrop-filter: blur(8px);
        }
        div[data-testid="stChatMessage"] *,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {
            color: #F3F4F6 !important;
        }
        /* Transparent header & bottom bar */
        header[data-testid="stHeader"],
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div {
            background: transparent !important;
        }
        /* Sidebar search & popover dark styling */
        section[data-testid="stSidebar"] input {
            background-color: rgba(24, 24, 32, 0.9) !important;
            color: #F3F4F6 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
        }
        div[data-testid="stPopover"] > button {
            background: rgba(24, 24, 32, 0.85) !important;
            color: #F3F4F6 !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 14px !important;
        }
        /* Buttons */
        .stButton > button {
            background: rgba(24, 24, 32, 0.85);
            color: #F3F4F6;
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 14px;
            font-size: 0.88rem;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background: rgba(124, 58, 237, 0.22);
            border-color: rgba(167, 139, 250, 0.6);
            color: #FFFFFF;
        }
        /* Chat input */
        div[data-testid="stChatInput"] textarea {
            background-color: rgba(24, 24, 32, 0.9) !important;
            color: #F3F4F6 !important;
            border-radius: 16px !important;
        }
        /* Mobile responsiveness */
        @media (max-width: 768px) {
            .block-container {
                padding: 1rem 0.75rem 4.5rem 0.75rem;
            }
            .motion-orb {
                width: 60px;
                height: 60px;
                margin-bottom: 12px;
            }
            .claude-greeting {
                margin: 18px 0 16px 0;
            }
            .claude-greeting h1 {
                font-size: 1.6rem;
            }
            .stButton > button {
                min-height: 46px;
                font-size: 0.9rem;
            }
            div[data-testid="stChatMessage"] {
                padding: 10px 12px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="MCP Chatbot", page_icon="✳", layout="centered")
inject_claude_css()

user_hash = get_current_user_hash()
if user_hash is None:
    # Top Navigation Header
    st.markdown(
        """
        <div style="display:flex; align-items:center; justify-content:space-between; padding:12px 0 24px 0; border-bottom:1px solid rgba(255,255,255,0.08); margin-bottom:28px;">
            <div style="font-weight:700; font-size:1.1rem; color:#FFFFFF;">
                <span style="color:#A78BFA;">✳</span> MCP Chatbot
            </div>
            <div style="display:flex; gap:20px; font-size:0.85rem; color:#9CA3AF;">
                <span>Features</span>
                <span>Architecture</span>
                <span>Security</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hero Section
    st.markdown(
        """
        <div class="claude-greeting" style="margin-top: 12px;">
            <div class="motion-orb"></div>
            <span class="claude-badge">LangGraph · Model Context Protocol · Supabase</span>
            <h1>Your Private <span class="user-accent">AI Assistant</span></h1>
            <p style="max-width:580px; margin: 10px auto 0 auto; line-height:1.6;">
                An intelligent assistant powered by OpenRouter, real-time DuckDuckGo web search,
                and live Alpha Vantage stock quotes — with isolated, persistent chat history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1, 1.4, 1])
    with c2:
        if st.button("Continue with Google →", use_container_width=True):
            st.login("google")

    # Features Section
    st.markdown("<div style='height:32px;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center; font-weight:600; margin-bottom:16px;'>Core Capabilities</h3>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
            <div style="background:rgba(24,24,32,0.75); border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:18px; height:100%;">
                <div style="font-size:1.3rem; margin-bottom:6px;">⚡</div>
                <div style="font-weight:600; margin-bottom:4px;">MCP Tool Server</div>
                <div style="color:#9CA3AF; font-size:0.85rem;">Live web search &amp; stock market quotes served over Model Context Protocol.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div style="background:rgba(24,24,32,0.75); border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:18px; height:100%;">
                <div style="font-size:1.3rem; margin-bottom:6px;">🔒</div>
                <div style="font-weight:600; margin-bottom:4px;">Private &amp; Isolated</div>
                <div style="color:#9CA3AF; font-size:0.85rem;">Google OAuth sign-in with per-user thread ownership and guardrails.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div style="background:rgba(24,24,32,0.75); border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:18px; height:100%;">
                <div style="font-size:1.3rem; margin-bottom:6px;">💾</div>
                <div style="font-weight:600; margin-bottom:4px;">Persistent Memory</div>
                <div style="color:#9CA3AF; font-size:0.85rem;">Conversations saved securely in Supabase Postgres across sessions.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # How It Works & Security Section
    st.markdown("<div style='height:32px;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="background:rgba(24,24,32,0.65); border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:22px; margin-bottom:24px;">
            <div style="font-weight:600; font-size:1.05rem; margin-bottom:10px;">How It Works &amp; Security</div>
            <div style="color:#9CA3AF; font-size:0.88rem; line-height:1.7;">
                1. <b>Authenticate:</b> Sign in with Google OAuth — your ID is SHA-256 hashed so nobody else can view or delete your chats.<br>
                2. <b>Reason &amp; Act:</b> LangGraph orchestrates OpenRouter models with an MCP stdio server (max 3 tool calls per turn).<br>
                3. <b>Protected:</b> XSRF &amp; CORS enabled, prompt-injection guardrails, untrusted tool data isolation, and daily rate limits.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Footer
    st.markdown(
        """
        <div style="text-align:center; padding:20px 0 8px 0; border-top:1px solid rgba(255,255,255,0.08); color:#6B7280; font-size:0.8rem;">
            © 2026 MCP Chatbot · Built with LangGraph, Model Context Protocol, Streamlit &amp; Supabase
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

settings = get_settings()
checkpointer, graph, _ = get_runtime()
user_label, is_oauth_user = get_current_user_display()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = make_thread_id(user_hash)

with st.sidebar:
    st.markdown("### ✳ MCP Chatbot")
    if st.button("＋ New", use_container_width=True):
        st.session_state.thread_id = make_thread_id(user_hash)
        st.rerun()

    search_query = st.text_input(
        "Search",
        placeholder="🔍 Search chats...",
        label_visibility="collapsed",
    ).strip().lower()

    st.markdown("---")
    st.caption("Recents")
    threads = run_async(list_user_threads_with_titles(graph, checkpointer, user_hash))
    if search_query:
        threads = [(tid, title) for tid, title in threads if search_query in title.lower()]
    if not threads:
        st.caption("No conversations yet.")
    for tid, title in threads:
        col1, col2 = st.columns([5, 1])
        prefix = "● " if tid == st.session_state.thread_id else ""
        if col1.button(f"{prefix}{title}", key=f"load_{tid}", use_container_width=True):
            if is_thread_owned_by(tid, user_hash):
                st.session_state.thread_id = tid
                st.rerun()
        with col2:
            with st.popover("⋮", use_container_width=True):
                if st.button("🗑️ Delete", key=f"del_{tid}", use_container_width=True):
                    run_async(delete_user_thread(tid, user_hash))
                    if st.session_state.thread_id == tid:
                        st.session_state.thread_id = make_thread_id(user_hash)
                    st.rerun()

    st.markdown("---")
    st.markdown(f"**{user_label}**")
    st.caption("Free plan")
    if is_oauth_user:
        if st.button("Log out", use_container_width=True):
            st.logout()

current_tid = st.session_state.thread_id
if not is_thread_owned_by(current_tid, user_hash):
    current_tid = make_thread_id(user_hash)
    st.session_state.thread_id = current_tid

config = {"configurable": {"thread_id": current_tid}}
state_snapshot = run_async(graph.aget_state(config))
history = format_history(state_snapshot.values.get("messages", []) if state_snapshot.values else [])

selected_prompt = None
if not history:
    first_name = user_label.split()[0] if user_label else "there"
    st.markdown(
        f"""
        <div class="claude-greeting">
            <div class="motion-orb"></div>
            <span class="claude-badge">Free plan · {settings.model_name}</span>
            <h1>Hi, <span class="user-accent">{first_name}</span><br>How can I help today?</h1>
            <p>Ask a question, search the web, or look up a stock ticker.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("📈 AAPL Stock Price", use_container_width=True):
            selected_prompt = "What is Apple's current stock price (AAPL)?"
    with c2:
        if st.button("🌐 Latest AI News", use_container_width=True):
            selected_prompt = "Search the web for the top AI news today."
    with c3:
        if st.button("💡 Explain MCP", use_container_width=True):
            selected_prompt = "Explain how Model Context Protocol (MCP) works in simple terms."

for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("How can I help you today?") or selected_prompt
if prompt:
    allowed, count = check_and_increment_daily_limit(user_hash)
    if not allowed:
        st.error(f"Daily message limit reached ({count} messages today). Please try again tomorrow.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = run_async(graph.ainvoke({"messages": [HumanMessage(content=prompt)]}, config=config))
            reply = ""
            for m in reversed(result.get("messages", [])):
                if isinstance(m, AIMessage) and m.content:
                    reply = str(m.content)
                    break
            st.markdown(reply or "No response generated.")
    if selected_prompt:
        st.rerun()
