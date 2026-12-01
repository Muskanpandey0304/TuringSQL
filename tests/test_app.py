"""Headless checks of the Streamlit page (no model server needed)."""
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"

st_testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture(autouse=True)
def small_database(tiny_db, monkeypatch):
    """The page only needs some database to start, so these tests run without the Olist data (e.g. in CI)."""
    monkeypatch.setenv("ASK_OLIST_DB", str(tiny_db))


def test_page_renders_without_question():
    at = st_testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Ask Olist"
    assert len(at.button) >= 6


def test_unreachable_server_shows_error_not_crash():
    at = st_testing.AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.text_input[0].set_value("http://127.0.0.1:9")      # nothing listens here
    at.sidebar.toggle[0].set_value(False)                          # skip glossary model loading
    at.text_input(key="question").set_value("How many orders are there?").run()
    assert not at.exception
    assert any("model request failed" in e.value for e in at.error)


@pytest.fixture
def model_server():
    """A stand-in for TuringServe that records each request and always answers with the same SQL."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            reply = {"id": "1", "object": "chat.completion", "created": 0, "model": "turingsql",
                     "choices": [{"index": 0, "finish_reason": "stop", "message": {
                         "role": "assistant", "content": "SELECT COUNT(*) AS n FROM fact_orders"}}]}
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()
    server.server_close()


def test_asks_the_fine_tuned_model_with_correct_column_types(model_server, tmp_path, monkeypatch):
    db = tmp_path / "marts.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE fact_orders (order_id TEXT, is_delivered)")       # no declared type, as in the marts
    conn.execute("INSERT INTO fact_orders VALUES ('o1', 1), ('o2', 0)")
    conn.commit()
    conn.close()
    monkeypatch.setenv("ASK_OLIST_DB", str(db))
    url, requests = model_server

    at = st_testing.AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.text_input[0].set_value(url)
    at.sidebar.toggle[0].set_value(False)
    at.text_input(key="question").set_value("How many orders are there?").run()

    assert not at.exception and not at.error
    assert requests[0]["model"] == "turingsql"
    assert "is_delivered INTEGER" in requests[0]["messages"][-1]["content"]
    assert at.dataframe[0].value["n"].tolist() == [2]
