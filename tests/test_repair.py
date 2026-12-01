import pytest

from turingsql.ask import AskOlist
from turingsql.benchmark import OLIST_DIR
from turingsql.eval.runner import Generation, RunConfig, run
from turingsql.repair import generate_with_repair, repair_messages
from turingsql.schema import connect_readonly, load_notes, serialize_schema

BAD = "SELECT no_such_column FROM fact_orders"
GOOD = "SELECT COUNT(*) FROM fact_orders"


def scripted(*replies):
    calls = []

    def generate(messages):
        calls.append(messages)
        return replies[min(len(calls), len(replies)) - 1]

    return generate, calls


def test_repair_messages_keep_the_original_prompt():
    base = [{"role": "user", "content": "q"}]
    out = repair_messages(base, BAD, "x" * 1000)
    assert out[:1] == base and out[1] == {"role": "assistant", "content": BAD}
    assert len(out[2]["content"]) < 450 and len(base) == 1


@pytest.mark.parametrize("replies, limit, calls_expected", [
    (["ok"], 3, 1),                  # runs first time
    (["a", "ok"], 3, 2),             # fixed on the retry
    (["a", "a", "ok"], 3, 2),        # same SQL again: stop
    (["a", "b", "c", "ok"], 2, 3),   # retry limit
    (["a", "ok"], 0, 1),             # retries off
])
def test_retry_stops(replies, limit, calls_expected):
    generate, calls = scripted(*replies)
    attempts = generate_with_repair(generate, [], lambda t: (t, None if t == "ok" else "boom"), limit)
    assert len(attempts) == calls_expected == len(calls)


def test_app_retries_with_the_database_error(tiny_db):
    generate, calls = scripted(BAD, GOOD)
    ans = AskOlist(tiny_db, generate, repairs=1).ask("how many orders?")
    assert ans.error is None and ans.sql == GOOD and ans.failed_sql[0][0] == BAD
    assert "no_such_column" in calls[1][-1]["content"]


def test_app_does_not_retry_by_default(tiny_db):
    generate, calls = scripted(BAD, GOOD)
    ans = AskOlist(tiny_db, generate).ask("how many orders?")
    assert ans.error and len(calls) == 1


def test_runner_records_first_attempt(tiny_db, tmp_path):
    generate, _ = scripted(Generation(BAD, 1.0, 10, 5), Generation(GOOD, 2.0, 30, 5))
    example = {"id": "q1", "db_path": tiny_db, "question": "how many orders?", "gold_sql": GOOD}
    summary = run([example], generate, RunConfig("r", "m", "fake", "tiny", max_repairs=1), tmp_path, progress=False)
    assert summary["ex_strict"]["acc"] == 1.0
    assert summary["repair"]["first_attempt_ex_strict"]["acc"] == 0.0 and summary["repair"]["fixed"] == 1
    assert summary["latency_s"]["mean"] == 3.0 and summary["mean_prompt_tokens"] == 10
    assert "became correct" in (tmp_path / "r" / "summary.md").read_text(encoding="utf-8")


def test_notes_add_keys_and_descriptions(tiny_db):
    notes = {"fact_orders": {"about": "one row per order", "primary_key": ["order_id"],
                             "columns": {"order_id": "the order"}}}
    text = serialize_schema(tiny_db, notes=notes)
    assert "-- fact_orders: one row per order" in text and "-- order_id: the order" in text
    assert serialize_schema(tiny_db, notes=None) == serialize_schema(tiny_db)


def test_notes_must_match_the_database(tiny_db):
    with pytest.raises(ValueError, match="fact_orders.nope"):
        serialize_schema(tiny_db, notes={"fact_orders": {"columns": {"nope": "?"}}})


def test_olist_notes_file_is_well_formed():
    full = load_notes(OLIST_DIR / "schema_notes.json")
    keys = load_notes(OLIST_DIR / "schema_notes.json", "keys")
    assert len(full) == 7 and all(n["about"] and n["columns"] and n["primary_key"] for n in full.values())
    assert all(set(n) == {"infer_types", "primary_key", "foreign_keys"} for n in keys.values())
    assert all(n == {"infer_types": True} for n in load_notes(OLIST_DIR / "schema_notes.json", "types").values())


def test_types_come_from_the_values_only_when_undeclared(tmp_path):
    import sqlite3

    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (declared TEXT, i, r, s, empty)")
    conn.execute("INSERT INTO t VALUES (1, 1, 1, 'a', NULL), (2, 2, 2.5, 3, NULL)")
    conn.commit()
    conn.close()
    assert "declared TEXT, i TEXT, r TEXT" in serialize_schema(db)                      # v1 behaviour unchanged
    assert "declared TEXT, i INTEGER, r REAL, s TEXT, empty TEXT" in serialize_schema(
        db, notes={"t": {"infer_types": True}})


def test_olist_notes_describe_every_column():
    db = OLIST_DIR / "olist_marts.db"
    if not db.is_file():
        pytest.skip("Olist database not built")
    notes = load_notes(OLIST_DIR / "schema_notes.json")
    conn = connect_readonly(db)
    for table, note in notes.items():
        columns = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
        assert sorted(note["columns"]) == sorted(columns), table
    conn.close()
    serialize_schema(db, notes=notes)
