# MCP Chatbot

An AI assistant built with **LangGraph**, **Model Context Protocol (MCP)**, **Streamlit**, and **Supabase Postgres**.

Live App: https://mcp-chatbot-pprg.onrender.com

## Features
- **MCP Tool Server** (`mcp_server/server.py`): `web_search` (DuckDuckGo) and `get_stock_price` (Alpha Vantage).
- **LangGraph Agent** (`chatbot/graph.py`): `trim_messages` history window, per-turn tool call cap (max 3), and untrusted tool output wrapping.
- **Auth & Isolation** (`chatbot/auth.py`, `app.py`): Google OAuth via `st.login("google")` with per-user thread isolation (`<user_hash>:<uuid>`) and daily rate limiting.
- **Storage** (`chatbot/storage.py`): Supabase Postgres via `DATABASE_URL` (falls back to local SQLite when empty).

## Setup
```bash
git clone https://github.com/Atha-x0/mcp-chatbot.git
cd mcp-chatbot
pip install -r requirements.txt
cp .env.example .env
```

Add your keys to `.env` (`OPENROUTER_API_KEY`, `ALPHA_VANTAGE_API_KEY`, `DATABASE_URL`) and run:
```bash
streamlit run app.py
```

## Tests
```bash
pytest
```
