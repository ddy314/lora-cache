"""Deterministic task metrics. Database evaluation is confined to read-only SQLite."""

import collections
import functools
import json
import re
import sqlite3
import string
from pathlib import Path


def normalize(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def qa_score(pred, gold):
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return 1.0, 1
    if a in ("yes", "no", "noanswer") or b in ("yes", "no", "noanswer"):
        return 0.0, 0
    match = sum((collections.Counter(a.split()) & collections.Counter(b.split())).values())
    return 2 * match / max(1, len(a.split()) + len(b.split())), 0


def matches(got, valid):
    if isinstance(valid, dict):
        if not isinstance(got, dict) or set(got) - set(valid):
            return False
        return all(
            (k not in got and isinstance(v, list) and "" in v) or (k in got and matches(got[k], v))
            for k, v in valid.items()
        )
    if not isinstance(valid, list):
        valid = [valid]
    for option in valid:
        if isinstance(option, dict):
            if matches(got, option):
                return True
        elif isinstance(option, bool) != isinstance(got, bool):
            continue
        elif option == got:
            return True
    return False


def parse_call(text):
    parts = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S)
    if len(parts) > 1 or text.count("<tool_call>") > 1:
        return None
    src = parts[0] if parts else text.strip()
    try:
        obj = json.loads(src)
        if isinstance(obj, list) and len(obj) == 1:
            obj = obj[0]
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            return None
        if not isinstance(obj.get("arguments"), dict):
            return None
        return obj
    except (ValueError, TypeError):
        return None


def sql_text(text):
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m[1]
    text = re.sub(r"^(?:SQL(?: query)?:\s*)", "", text.strip(), flags=re.I)
    return text.strip()


@functools.lru_cache(maxsize=32)
def database(key):
    if not re.fullmatch("[a-zA-Z0-9_]+", key):
        raise ValueError(key)
    path = Path("tmp/data/db/databases") / key / (key + ".sqlite")
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA trusted_schema=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4_000_000)
    con.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 5000)
    con.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 16)

    def auth(action, arg, fun, db, source):
        if action in {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT}:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (fun or "").lower() not in {
            "load_extension",
            "writefile",
            "readfile",
            "zeroblob",
            "randomblob",
            "printf",
            "format",
            "fts3_tokenizer",
        }:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    con.set_authorizer(auth)
    return con


def execute(key, sql):
    if not re.match(r"^\s*(select|with)\b", sql, re.I):
        raise ValueError("not a query")
    con = database(key)
    step = iter(range(5000))
    con.set_progress_handler(lambda: 0 if next(step, None) is not None else 1, 10000)
    try:
        cur = con.execute(sql)
        out = []
        for row in cur:
            if len(out) >= 100000:
                raise ValueError("large result set")
            out.append(tuple(row))
        return out
    finally:
        con.set_progress_handler(None, 0)


def judge(case, text):
    if case.task == "qa":
        gold = case.gold if isinstance(case.gold, list) else [case.gold]
        f, em = max(qa_score(text, g) for g in gold)
        return dict(score=f, em=em)
    if case.task == "tool":
        obj = parse_call(text)
        correct = int(obj is not None and obj["name"] in case.gold)
        return dict(
            score=int(bool(correct and matches(obj["arguments"], case.gold[obj["name"]]))),
            name=correct,
            valid=int(obj is not None),
        )
    if case.task == "sql":
        if case.split == "train":
            return dict(score=int(normalize(text) == normalize(case.target)))
        db, sql = case.gold
        gold = execute(db, sql)
        try:
            pred = execute(db, sql_text(text))
        except (sqlite3.Error, ValueError, OverflowError, UnicodeError):
            return dict(score=0, valid=0)
        passed = (
            pred == gold
            if re.search(r"\border\s+by\b", sql, re.I)
            else collections.Counter(pred) == collections.Counter(gold)
        )
        return dict(score=int(passed), valid=1)
    raise ValueError(case.task)
