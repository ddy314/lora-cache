"""Public calls, database queries and multi-hop questions. No generated code is executed."""

import hashlib
import json
import random
from dataclasses import dataclass

from src.corpus import DATA, parquet, qa_prompt, schemas, sql_prompt, tool_prompt


@dataclass
class Case:
    uid: str
    task: str
    prompt: str
    target: str
    gold: object
    cluster: str
    split: str

    @property
    def digest(self):
        return hashlib.sha256(self.prompt.encode()).hexdigest()


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def _first(rules):
    if isinstance(rules, list):
        chosen = rules[0]
        if isinstance(chosen, dict):
            return _first(chosen)
        return chosen
    if isinstance(rules, dict):
        return {
            k: _first(x) for k, x in rules.items() if x != [] and not (isinstance(x, list) and "" in x)
        }
    return rules


def tools(split):
    file = (
        "BFCL_v3_"
        + ("live_multiple" if split == "main" else "multiple" if split == "extra" else "simple")
        + ".json"
    )
    root = DATA / "bfcl"
    truth = {x["id"]: x["ground_truth"] for x in jsonl(root / "possible_answer" / file)}
    for x in jsonl(root / file):
        messages = x["question"][0]
        if x["id"] not in truth or len(messages) != 1 or messages[0]["role"] != "user":
            continue
        functions = [{"type": "function", "function": f} for f in x["function"]]
        prompt = tool_prompt(functions, messages[0]["content"])
        gold = truth[x["id"]]
        assert len(gold) == 1 and len(gold[0]) == 1
        name, args = next(iter(gold[0].items()))
        y = (
            "<tool_call>\n"
            + json.dumps(dict(name=name, arguments=_first(args)), ensure_ascii=False)
            + "\n</tool_call>"
        )
        cluster = hashlib.sha256(
            json.dumps(sorted(t["name"] for t in x["function"])).encode()
        ).hexdigest()[:16]
        yield Case(x["id"], "tool", prompt, y, gold[0], cluster, file)


def sql(split):
    db = schemas()
    data = "train" if split == "dev" else "validation"
    for i, x in enumerate(parquet("spider", data)):
        key = x["db_id"]
        yield Case(
            f"spider-{data}-{i}",
            "sql",
            sql_prompt(db[key], x["question"]),
            x["query"],
            (key, x["query"]),
            key,
            data,
        )


def qa(split):
    if split == "dev":
        for i, x in enumerate(parquet("coqa", "train")):
            text = x["answers"]["input_text"][0]
            yield Case(
                f"coqa-train-{i}",
                "qa",
                qa_prompt(x["story"], x["questions"][0]),
                text,
                text,
                str(i),
                "train",
            )
    elif split == "extra":
        for x in parquet("squad", "validation"):
            text = x["answers"]["text"]
            yield Case(
                x["id"], "qa", qa_prompt(x["context"], x["question"]), text[0], text, x["title"], "SQuAD"
            )
    else:
        for x in parquet("hotpot", "validation"):
            c = x["context"]
            blocks = [title + "\n" + "".join(sents) for title, sents in zip(c["title"], c["sentences"])]
            yield Case(
                x["id"],
                "qa",
                qa_prompt("\n\n".join(blocks), x["question"]),
                x["answer"],
                x["answer"],
                x["id"],
                "HotpotQA",
            )


def cases(task, split="main", seed=27419):
    rows = list({"tool": tools, "sql": sql, "qa": qa}[task](split))
    assert len({x.uid for x in rows}) == len(rows)
    random.Random(seed).shuffle(rows)
    unique = {}
    for x in rows:
        unique.setdefault(x.digest, x)
    return list(unique.values())


def select(tok, task, split, count, limit=3072, offset=0, seed=27419):
    selected = []
    if split == "common":
        pool = json.loads((DATA.parents[1] / "configs/common.json").read_text())
        assert seed == pool["seed"] and limit == pool["limit"]
        mapping = {x.uid: x for x in cases(task, "main", seed)}
        for uid, digest in pool["tasks"][task][offset : offset + count]:
            x = mapping[uid]
            assert x.digest == digest
            ids = tok.encode(x.prompt, add_special_tokens=False)
            assert 64 <= len(ids) <= limit
            selected.append((x, ids))
        assert len(selected) == count
        return selected
    for x in cases(task, split, seed):
        tokens = tok.encode(x.prompt, add_special_tokens=False)
        if 64 <= len(tokens) <= limit:
            selected.append((x, tokens))
        if len(selected) >= count + offset:
            break
    if len(selected) < count + offset:
        raise ValueError((task, len(selected), count, offset))
    return selected[offset:]


def experts(model):
    if model == "q7":
        return ["tool", "sql", "rag", "call", "sql2"]
    return [f"{model}-{s}" for s in ("tool", "sql", "qa")]


def pairs(model, task):
    names = experts(model)
    idx = {"tool": 0, "sql": 1, "qa": 2}[task]
    reader = names[idx]
    writers = [n for n in names if n != reader]
    return reader, writers
