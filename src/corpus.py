"""Calibration streams use public input text only. Test splits are loaded separately."""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch

DATA = Path(__file__).resolve().parents[1] / "tmp/data"


def parquet(corpus, split):
    return pq.read_table(next((DATA / corpus).glob(f"*/{split}-*.parquet"))).to_pylist()


def hermes():
    return json.loads((DATA / "hermes/func-calling-singleturn.json").read_text())


def stream(tok, count=64, length=512, seed=521):
    """Reproducible, packed unlabeled records. No answers or task validation data."""
    rng = random.Random(seed)
    a = list(dict.fromkeys(x["context"] for x in parquet("squad", "train")))
    b = list(dict.fromkeys(x["passage"] for x in parquet("boolq", "train")))
    c = list(dict.fromkeys(x["tools"] for x in hermes() if x.get("tools")))
    rows = []
    for group, num in [(a, (count + 2) // 3), (b, (count + 1) // 3), (c, count // 3)]:
        rng.shuffle(group)
        pool = []
        for text in group:
            pool.extend(tok.encode(text + "\n\n", add_special_tokens=False))
            if len(pool) >= num * length:
                break
        assert len(pool) >= num * length
        rows.extend([pool[i : i + length] for i in range(0, num * length, length)])
    rng.shuffle(rows)
    return torch.tensor(rows, dtype=torch.long)


def schemas():
    import zipfile

    with zipfile.ZipFile(DATA / "spidersrc/spider_data.zip") as z:
        tables = json.loads(z.read("spider_data/tables.json"))
    out = {}
    for t in tables:
        cols = t["column_names_original"]
        names = t["table_names_original"]
        text = [
            nm + "(" + ", ".join(name for i, name in cols if i == idx) + ")"
            for idx, nm in enumerate(names)
        ]

        def col(j):
            return names[cols[j][0]] + "." + cols[j][1]

        if t["foreign_keys"]:
            text.append(
                "Foreign keys: " + ", ".join(col(i) + " = " + col(j) for i, j in t["foreign_keys"])
            )
        out[t["db_id"]] = "\n".join(text)
    return out


def dialog(system, user):
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def sql_prompt(schema, question):
    return dialog(
        "Write one SQLite query using the given database schema. Return only the SQL query.",
        "Schema:\n" + schema + "\n\nQuestion: " + question,
    )


def qa_prompt(context, question):
    return dialog(
        "Use the passages to answer the question. Give only the short answer, without explanation.",
        context + "\n\nQuestion: " + question,
    )


def tool_prompt(tools, question):
    schema = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return dialog(
        "You are a helpful assistant.\n\n# Tools\n\nYou may call one or more functions to assist with the user query."
        "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        + schema
        + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
        '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>',
        question,
    )


def train_examples(task):
    if task == "sql":
        db = schemas()
        for i, x in enumerate(parquet("spider", "train")):
            yield str(i), sql_prompt(db[x["db_id"]], x["question"]), x["query"]
    elif task == "qa":
        for x in parquet("squad", "train"):
            yield x["id"], qa_prompt(x["context"], x["question"]), x["answers"]["text"][0]
    elif task == "tool":
        for x in hermes():
            msgs = x["conversations"]
            try:
                tools = json.loads(x["tools"])
            except (TypeError, ValueError):
                continue
            yield x["id"], tool_prompt(tools, msgs[1]["value"]), msgs[-1]["value"].strip()
    else:
        raise ValueError(task)
