"""Unit tests for the public, task-local graders."""

import sqlite3
from types import SimpleNamespace

import pytest

from src.judge import database, execute, judge, matches, parse_call, qa_score, sql_text


def test_short_answers():
    assert qa_score("The Niagara Falls!", "Niagara falls") == (1.0, 1)
    assert qa_score("yes and no", "yes") == (0.0, 0)
    assert qa_score("wood wood forest", "wood forest") == (0.8, 0)
    assert qa_score("", "unseen") == (0.0, 0)
    q = SimpleNamespace(task="qa", gold=["Toronto", "Vancouver"])
    assert judge(q, "Vancouver") == dict(score=1.0, em=1)


def test_one_call_and_typed_options():
    s = '{"name":"get","arguments":{"key":1}}'
    t = f"<tool_call>{s}</tool_call>"
    assert parse_call(t) == parse_call(s) == parse_call("[" + s + "]")
    assert parse_call(t + t) is None and parse_call("[" + s + "," + s + "]") is None
    assert parse_call('{"name":"f","arguments":"test"}') is None
    case = SimpleNamespace(task="tool", gold={"get": {"key": [1], "lang": ["en", ""]}})
    assert judge(case, t) == dict(score=1, name=1, valid=1)
    assert judge(case, t.replace("1", "true"))["score"] == 0
    assert not matches({"key": 1, "extra": 3}, case.gold["get"])
    assert matches({"a": {"k": 2}}, {"a": [{"k": [2]}]})
    assert matches({"a": [1, 2]}, {"a": [[1, 2], [3]]})


def test_execution_grader(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database.cache_clear()
    d = tmp_path / "tmp" / "data" / "db" / "databases" / "tiny"
    d.mkdir(parents=True)
    con = sqlite3.connect(d / "tiny.sqlite")
    con.executescript("CREATE TABLE items(i INTEGER); INSERT INTO items VALUES(2),(1),(2);")
    con.close()
    q = "SELECT i FROM items"
    test = SimpleNamespace(task="sql", gold=("tiny", q), split="validation")
    assert sql_text("SQL query: " + q) == q
    assert (
        judge(test, "Render\n" + chr(96) * 3 + "sql\n" + q + " ORDER BY i\n" + chr(96) * 3)["score"] == 1
    )
    assert judge(test, "SELECT DISTINCT i FROM items")["score"] == 0
    test.gold = ("tiny", q + " ORDER BY i")
    assert judge(test, q)["score"] == 0
    assert judge(test, q + "; DELETE FROM items")["valid"] == 0
    for s in ["DROP TABLE items", "PRAGMA table_list", "WITH x AS (SELECT 1) DELETE FROM items"]:
        assert judge(test, s)["valid"] == 0
    with pytest.raises(ValueError):
        database("../other")
    with pytest.raises(sqlite3.Error):
        database("tiny").execute("DELETE FROM items")
    assert execute("tiny", q) == [(2,), (1,), (2,)]
    database.cache_clear()
