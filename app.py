import asyncio
import sys
import threading
import streamlit as st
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
    list_user_threads,
)

# Background event loop for async LangGraph + MCP calls
_ASYNC_LOOP = asyncio.SelectorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP).result()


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
    try:
        user_obj = getattr(st, "user", None)
        if user_obj is not None and hasattr(user_obj, "is_logged_in"):
            if not user_obj.is_logged_in:
                return None
            ident = getattr(user_obj, "email", None) or getattr(user_obj, "sub", None) or "google-user"
            return hash_user_id(ident)
    except Exception:
        pass
    return hash_user_id("local-dev-user")


def format_history(messages) -> list[dict]:
    """Filter to only human messages and non-empty AI replies for display."""
    formatted = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            formatted.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage) and msg.content:
            formatted.append({"role": "assistant", "content": str(msg.content)})
    return formatted


def inject_custom_css():
    st.markdown(
        """
        <style>
        /* Main dark plum/charcoal gradient background */
        .stApp {
            background: radial-gradient(circle at 20% 15%, #231934 0%, #12111a 45%, #0c0b12 100%);
            color: #f3f4f6;
        }
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #171424 0%, #100e19 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }
        /* Top bar & hero */
        .hero-box {
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.14), rgba(249, 115, 22, 0.08));
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 20px;
            padding: 28px 32px;
            margin-bottom: 20px;
            backdrop-filter: blur(10px);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 6px 0;
            background: linear-gradient(90deg, #ffffff 0%, #c4b5fd 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-sub {
            color: #9ca3af;
            font-size: 0.95rem;
            margin: 0;
        }
        .status-pill {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            background: rgba(139, 92, 246, 0.18);
            color: #ddd6fe;
            border: 1px solid rgba(139, 92, 246, 0.35);
            margin-right: 8px;
        }
        /* Chat messages */
        div[data-testid="stChatMessage"] {
            background: rgba(255, 255, 255, 0.035);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 16px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }
        /* Buttons */
        .stButton > button {
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            background: rgba(255, 255, 255, 0.05);
            color: #f3f4f6;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            border-color: rgba(139, 92, 246, 0.6);
            background: rgba(139, 92, 246, 0.18);
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="MCP Chatbot", page_icon="✨", layout="wide")
inject_custom_css()

user_hash = get_current_user_hash()
if user_hash is None:
    st.markdown(
        """
        <div class="hero-box" style="max-width: 520px; margin: 80px auto; text-align: center;">
            <h1 class="hero-title">Welcome to MCP Chatbot</h1>
            <p class="hero-sub">Sign in with Google to access your private conversations, web search, and stock tools.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_l, col_c, col_r = st.columns([1, 1, 1])
    with col_c:
        if st.button("Log in with Google", use_container_width=True):
            st.login("google")
    st.stop()

settings = get_settings()
checkpointer, graph, _ = get_runtime()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = make_thread_id(user_hash)

with st.sidebar:
    st.markdown("### ✨ MCP Assistant")
    st.caption(f"Model: `{settings.model_name}`")
    if st.button("＋ New Conversation", use_container_width=True):
        st.session_state.thread_id = make_thread_id(user_hash)
        st.rerun()

    st.markdown("---")
    st.markdown("**Recent Chats**")
    threads = run_async(list_user_threads(checkpointer, user_hash))
    if not threads:
        st.caption("No saved conversations yet.")
    for tid in threads:
        col1, col2 = st.columns([4, 1])
        label = tid.split(":", 1)[1][:8]
        is_active = tid == st.session_state.thread_id
        prefix = "🟣 " if is_active else "💬 "
        if col1.button(f"{prefix}Chat {label}", key=f"load_{tid}", use_container_width=True):
            if is_thread_owned_by(tid, user_hash):
                st.session_state.thread_id = tid
                st.rerun()
        if col2.button("🗑️", key=f"del_{tid}"):
            run_async(delete_user_thread(tid, user_hash))
            if st.session_state.thread_id == tid:
                st.session_state.thread_id = make_thread_id(user_hash)
            st.rerun()

current_tid = st.session_state.thread_id
if not is_thread_owned_by(current_tid, user_hash):
    current_tid = make_thread_id(user_hash)
    st.session_state.thread_id = current_tid

config = {"configurable": {"thread_id": current_tid}}
state_snapshot = run_async(graph.aget_state(config))
history = format_history(state_snapshot.values.get("messages", []) if state_snapshot.values else [])

# Top status bar
st.markdown(
    f"""
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:14px;">
        <div>
            <span class="status-pill">⚡ MCP Tools Active</span>
            <span class="status-pill">🔍 Web Search</span>
            <span class="status-pill">📈 Stock Quotes</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

selected_prompt = None
if not history:
    st.markdown(
        """
        <div class="hero-box">
            <h1 class="hero-title">How Can I Help You?</h1>
            <p class="hero-sub">Ask anything, search the live web, or look up real-time stock quotes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("📈 Apple Stock Price\n\nCheck latest AAPL quote", use_container_width=True):
            selected_prompt = "What is Apple's current stock price (AAPL)?"
    with c2:
        if st.button("🌐 Latest AI News\n\nSearch recent headlines", use_container_width=True):
            selected_prompt = "Search the web for the top AI news today."
    with c3:
        if st.button("💡 Explain MCP\n\nHow tools work here", use_container_width=True):
            selected_prompt = "Explain how Model Context Protocol (MCP) works in simple terms."

for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a question...") or selected_prompt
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
