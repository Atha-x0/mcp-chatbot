import datetime
import sqlite3
from pathlib import Path
import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from chatbot.auth import is_thread_owned_by
from chatbot.config import get_settings


def _ensure_usage_table_sqlite(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_usage (
                user_hash TEXT NOT NULL,
                usage_date TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_hash, usage_date)
            )
            """
        )
        conn.commit()


def check_and_increment_daily_limit(user_hash: str, limit: int | None = None, db_path: str | None = None) -> tuple[bool, int]:
    """
    Check whether user_hash is within the daily limit and increment if allowed.
    Returns (allowed, current_count_after_check).
    """
    settings = get_settings()
    resolved_limit = limit if limit is not None else settings.daily_limit_per_user
    today = datetime.date.today().isoformat()

    if settings.database_url and not db_path:
        return _check_and_increment_postgres(settings.database_url, user_hash, today, resolved_limit)

    resolved_path = db_path or settings.database_path
    _ensure_usage_table_sqlite(resolved_path)
    with sqlite3.connect(resolved_path) as conn:
        row = conn.execute(
            "SELECT count FROM daily_usage WHERE user_hash = ? AND usage_date = ?",
            (user_hash, today),
        ).fetchone()
        current = row[0] if row else 0
        if current >= resolved_limit:
            return False, current

        new_count = current + 1
        conn.execute(
            """
            INSERT INTO daily_usage (user_hash, usage_date, count)
            VALUES (?, ?, ?)
            ON CONFLICT(user_hash, usage_date) DO UPDATE SET count = excluded.count
            """,
            (user_hash, today, new_count),
        )
        conn.commit()
        return True, new_count


def _check_and_increment_postgres(database_url: str, user_hash: str, today: str, limit: int) -> tuple[bool, int]:
    import psycopg

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_usage (
                    user_hash TEXT NOT NULL,
                    usage_date TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_hash, usage_date)
                )
                """
            )
            cur.execute(
                "SELECT count FROM daily_usage WHERE user_hash = %s AND usage_date = %s",
                (user_hash, today),
            )
            row = cur.fetchone()
            current = row[0] if row else 0
            if current >= limit:
                return False, current

            new_count = current + 1
            cur.execute(
                """
                INSERT INTO daily_usage (user_hash, usage_date, count)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_hash, usage_date) DO UPDATE SET count = EXCLUDED.count
                """,
                (user_hash, today, new_count),
            )
        conn.commit()
        return True, new_count


async def create_checkpointer():
    """Create and return an async LangGraph checkpointer (Postgres if DATABASE_URL is set, else SQLite)."""
    settings = get_settings()
    if settings.database_url:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        cm = AsyncPostgresSaver.from_conn_string(settings.database_url)
        saver = await cm.__aenter__()
        await saver.setup()
        return saver, cm

    conn = await aiosqlite.connect(settings.database_path)
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    return saver, conn


async def list_user_threads(checkpointer, user_hash: str) -> list[str]:
    """List thread IDs owned by user_hash."""
    threads: set[str] = set()
    async for checkpoint in checkpointer.alist(None):
        tid = checkpoint.config.get("configurable", {}).get("thread_id", "")
        if is_thread_owned_by(tid, user_hash):
            threads.add(tid)
    return sorted(threads)


async def list_user_threads_with_titles(graph, checkpointer, user_hash: str) -> list[tuple[str, str]]:
    """Return [(thread_id, title), ...] using the first human message as the title."""
    from langchain_core.messages import HumanMessage

    tids = await list_user_threads(checkpointer, user_hash)
    results: list[tuple[str, str]] = []
    for tid in tids:
        title = f"Chat {tid.split(':', 1)[1][:6]}"
        try:
            snap = await graph.aget_state({"configurable": {"thread_id": tid}})
            msgs = snap.values.get("messages", []) if snap.values else []
            for m in msgs:
                if isinstance(m, HumanMessage) and str(m.content).strip():
                    raw = " ".join(str(m.content).strip().split())
                    title = raw[:28] + ("…" if len(raw) > 28 else "")
                    break
        except Exception:
            pass
        results.append((tid, title))
    return results


async def delete_user_thread(thread_id: str, user_hash: str, db_path: str | None = None) -> bool:
    """Delete a thread only if it is owned by user_hash."""
    if not is_thread_owned_by(thread_id, user_hash):
        return False

    settings = get_settings()
    if settings.database_url and not db_path:
        import psycopg

        with psycopg.connect(settings.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM checkpoints WHERE thread_id = %s", (thread_id,))
                cur.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (thread_id,))
            conn.commit()
        return True

    resolved_path = db_path or settings.database_path
    async with aiosqlite.connect(resolved_path) as conn:
        await conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
        await conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
        await conn.commit()
    return True
