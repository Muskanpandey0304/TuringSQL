"""Turn a SQLite database into the schema text the model sees.

The output is deterministic: tables in alphabetical order, columns in database order, sample rows
taken by rowid. A stable schema text means a stable prompt prefix, which TuringServe's prefix cache
can reuse across questions (PROJECT_PLAN.md section 7.3).
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file read-only. Fails if the file does not exist (never creates one)."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def list_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _fmt(value: object, max_len: int) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        text = f"{value:.6g}"           # -22.89456108964741 -> -22.8946; keeps prompts short
    else:
        text = str(value).replace("\n", " ")
    return text if len(text) <= max_len else text[: max_len - 3].rstrip() + "..."


NOTE_LEVELS = ("types", "keys", "full")


def load_notes(path: str | Path, level: str = "full") -> dict:
    """Table descriptions for a database that does not declare them itself (data/olist/schema_notes.json).

    Each level includes the one before it:
    "types"  a column with no declared type gets the type of its values, instead of the TEXT fallback
    "keys"   plus primary and foreign keys
    "full"   plus table and column descriptions
    """
    if level not in NOTE_LEVELS:
        raise ValueError(f"level must be one of {NOTE_LEVELS}, not {level!r}")
    tables = json.loads(Path(path).read_text(encoding="utf-8"))["tables"]
    kept = {"types": (), "keys": ("primary_key", "foreign_keys"),
            "full": ("primary_key", "foreign_keys", "about", "columns")}[level]
    return {t: {"infer_types": True, **{k: v for k, v in n.items() if k in kept}} for t, n in tables.items()}


def value_type(conn: sqlite3.Connection, table: str, column: str) -> str:
    """INTEGER, REAL or TEXT, from the values stored in a column (TEXT when it is empty or mixed with text)."""
    sql = f"SELECT DISTINCT typeof({_quote(column)}) FROM {_quote(table)} WHERE {_quote(column)} IS NOT NULL"
    kinds = {r[0] for r in conn.execute(sql)}
    if kinds == {"integer"}:
        return "INTEGER"
    if kinds and kinds <= {"integer", "real"}:
        return "REAL"
    return "TEXT"


def _check_notes(conn: sqlite3.Connection, notes: dict) -> None:
    """Fail loudly if the descriptions name a table or column the database does not have."""
    columns = {t: {r[1] for r in conn.execute(f"PRAGMA table_info({_quote(t)})")} for t in list_tables(conn)}
    for table, note in notes.items():
        named = [(table, c) for c in [*note.get("primary_key", []), *note.get("columns", {})]]
        for col, ref_table, ref_col in note.get("foreign_keys", []):
            named += [(table, col), (ref_table, ref_col)]
        for t, c in named:
            if c not in columns.get(t, set()):
                raise ValueError(f"schema notes name {t}.{c}, which is not in the database")


def table_ddl(conn: sqlite3.Connection, table: str, note: dict | None = None) -> str:
    """A normalised CREATE TABLE line built from PRAGMA info, not the stored (free-form) SQL.

    `note` adds keys the database does not declare, written the same way as declared ones.
    """
    note = note or {}
    cols = conn.execute(f"PRAGMA table_info({_quote(table)})").fetchall()
    # table_info rows: (cid, name, type, notnull, default, pk)
    col_defs = []
    for _, name, ctype, _, _, pk in cols:
        if not ctype and note.get("infer_types"):
            ctype = value_type(conn, table, name)
        col = f"{name} {ctype or 'TEXT'}".strip()
        if pk or name in note.get("primary_key", []):
            col += " PRIMARY KEY"
        col_defs.append(col)
    fks = conn.execute(f"PRAGMA foreign_key_list({_quote(table)})").fetchall()
    # foreign_key_list rows: (id, seq, table, from, to, on_update, on_delete, match)
    for fk in fks:
        col_defs.append(f"FOREIGN KEY ({fk[3]}) REFERENCES {fk[2]}({fk[4]})")
    for col_name, ref_table, ref_col in note.get("foreign_keys", []):
        clause = f"FOREIGN KEY ({col_name}) REFERENCES {ref_table}({ref_col})"
        if clause not in col_defs:
            col_defs.append(clause)
    return f"CREATE TABLE {table} ({', '.join(col_defs)});"


def sample_rows(conn: sqlite3.Connection, table: str, n: int, max_value_len: int) -> list[str]:
    if n <= 0:
        return []
    rows = conn.execute(f"SELECT * FROM {_quote(table)} LIMIT {int(n)}").fetchall()
    return ["-- " + " | ".join(_fmt(v, max_value_len) for v in row) for row in rows]


def serialize_schema(db_path: str | Path, tables: Iterable[str] | None = None, n_sample_rows: int = 2,
                     max_value_len: int = 24, notes: dict | None = None) -> str:
    """Schema text for the prompt. `tables` limits it to a subset (schema pruning); order is still sorted.

    `notes` (see load_notes) adds keys and descriptions. Without it the text is exactly the v1 schema.
    """
    with connect_readonly(db_path) as conn:
        available = list_tables(conn)
        chosen = available if tables is None else sorted(set(tables))
        missing = set(chosen) - set(available)
        if missing:
            raise KeyError(f"tables not in database: {sorted(missing)}")
        if notes:
            _check_notes(conn, notes)
        blocks = []
        for t in chosen:
            note = (notes or {}).get(t, {})
            lines = []
            if note.get("about"):
                lines.append(f"-- {t}: {note['about']}")
            lines.append(table_ddl(conn, t, note))
            if note.get("columns"):
                lines.append("-- columns:")
                lines += [f"-- {c}: {text}" for c, text in note["columns"].items()]
            samples = sample_rows(conn, t, n_sample_rows, max_value_len)
            if samples:
                lines.append("-- sample rows:")
                lines += samples
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
