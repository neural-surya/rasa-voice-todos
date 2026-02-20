"""
SQLite database operations for the Voice Todo App.
"""
import sqlite3
import os

DATABASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "todos.db")


def get_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the todos table if it does not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS todos (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            item        TEXT    NOT NULL UNIQUE COLLATE NOCASE,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()
    print("[DB] Database initialized at:", DATABASE)


def add_todo(item: str) -> dict:
    """
    Insert a new todo item.

    Returns:
        {"added": True}  on success
        {"added": False, "reason": "duplicate"}  if item already exists
    """
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO todos (item) VALUES (?)", (item.strip(),))
        conn.commit()
        return {"added": True}
    except sqlite3.IntegrityError:
        return {"added": False, "reason": "duplicate"}
    finally:
        conn.close()   # always release, even on IntegrityError


def remove_todo(item: str) -> dict:
    """
    Delete a todo item (case-insensitive match).

    Returns:
        {"removed": True}  on success
        {"removed": False, "reason": "not_found"}  if item was not in the list
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM todos WHERE item = ? COLLATE NOCASE", (item.strip(),))
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    if affected:
        return {"removed": True}
    return {"removed": False, "reason": "not_found"}


def get_all_todos() -> list:
    """Return all todo items ordered by insertion time."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT item FROM todos ORDER BY created_at ASC")
    rows = cursor.fetchall()
    conn.close()
    return [row["item"] for row in rows]


def clear_all_todos() -> int:
    """Delete every todo item and return the number of rows deleted."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM todos")
    count = cursor.rowcount
    conn.commit()
    conn.close()
    return count
