"""Give the model one more try when its SQL does not run.

Only the database's error message is fed back. Nothing about the correct answer is used, so this works the
same way for a real user as in evaluation. A query that runs but returns the wrong rows is not detected.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

REPAIR_REQUEST = "That query failed with this error:\n{error}\nWrite a corrected SQLite query. Output only SQL."
MAX_ERROR_CHARS = 300


@dataclass
class Attempt:
    output: Any               # whatever the generator returned
    sql: str
    error: str | None         # why the SQL did not run, None if it ran


def repair_messages(messages: list[dict[str, str]], sql: str, error: str) -> list[dict[str, str]]:
    """The original prompt, the failed SQL as the model's turn, then the error. Earlier retries are dropped."""
    return [*messages,
            {"role": "assistant", "content": sql},
            {"role": "user", "content": REPAIR_REQUEST.format(error=error[:MAX_ERROR_CHARS])}]


def generate_with_repair(generate: Callable[[list[dict[str, str]]], Any],
                         messages: list[dict[str, str]],
                         inspect: Callable[[Any], tuple[str, str | None]],
                         max_repairs: int) -> list[Attempt]:
    """Generate, and retry up to `max_repairs` times while the SQL fails. Returns every attempt in order.

    `inspect` turns a generator output into (sql, error). Retrying stops early if the model repeats the same
    SQL, because greedy decoding would then only go round in circles.
    """
    output = generate(messages)
    attempts = [Attempt(output, *inspect(output))]
    while len(attempts) <= max_repairs and (error := attempts[-1].error) is not None:
        last = attempts[-1]
        output = generate(repair_messages(messages, last.sql, error))
        attempts.append(Attempt(output, *inspect(output)))
        if attempts[-1].sql == last.sql:
            break
    return attempts
