"""Recorded dialogue inputs. These traces measure conditional fidelity at real user turns."""

import hashlib
import json
import random
from dataclasses import dataclass

from src.corpus import DATA, parquet, qa_prompt
from src.tasks import jsonl


@dataclass
class Dialogue:
    uid: str
    blocks: list
    probes: list
    prefix: int
    domain: str

    @property
    def length(self):
        return sum(map(len, self.blocks))

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.blocks).encode()).hexdigest()


TOOLS = {
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
}


def tool_traces():
    root = DATA / "bfturn"
    file = "BFCL_v3_multi_turn_base.json"
    answers = {x["id"]: x["ground_truth"] for x in jsonl(root / "possible_answer" / file)}
    docs = {
        k: (root / "multi_turn_func_doc" / (v + ".json")).read_text().strip() for k, v in TOOLS.items()
    }
    for x in jsonl(root / file):
        uid = x["id"]
        if uid not in answers:
            continue
        q = x["question"]
        calls = answers[uid]
        if len(q) != len(calls) or any(len(y) != 1 or y[0]["role"] != "user" for y in q):
            continue
        if any(not actions for actions in calls):
            continue
        domain = x["involved_classes"]
        user = [y[0]["content"] for y in q]
        schema = "\n".join(docs[c] for c in domain)
        prompt = (
            "<|im_start|>system\nHelp the user with the following tools. Write one function call per line.\n"
            + schema
            + "\nInitial state\n"
            + json.dumps(x["initial_config"], ensure_ascii=False)
            + "<|im_end|>\n<|im_start|>user\n"
            + user[0]
            + "<|im_end|>\n"
        )
        yield uid, prompt, user, ["\n".join(c) for c in calls], "/".join(domain)


def reading_traces():
    for i, x in enumerate(parquet("coqa", "validation")):
        answers = x["answers"]["input_text"]
        questions = x["questions"]
        assert len(answers) == len(questions)
        prompt = qa_prompt(x["story"], questions[0]).removesuffix("<|im_start|>assistant\n")
        yield f"coqa-valid-{i}", prompt, questions, answers, x["source"]


def conversations(tok, task, count, turns, max_length=8192, seed=2129):
    traces = list((reading_traces if task == "coqa" else tool_traces)())
    random.Random(seed).shuffle(traces)
    enc = lambda x: tok.encode(x, add_special_tokens=False)
    cue = enc("<|im_start|>assistant\n")
    out = []
    for uid, prompt, q, y, domain in traces:
        if len(y) < turns:
            continue
        first = enc(prompt)
        blocks = [first]
        probes = []
        for j in range(turns):
            a = enc(y[j] + "<|im_end|>\n")
            n = 0 if tok.eos_token_id not in a else a.index(tok.eos_token_id) + 1
            if not n:
                raise ValueError(uid)
            probes.append(min(n, 16))
            user = enc("<|im_start|>user\n" + q[j + 1] + "<|im_end|>\n") if j + 1 < turns else []
            blocks.append(cue + a + user)
        conv = Dialogue(uid, blocks, probes, len(cue), domain)
        if conv.length > max_length:
            continue
        out.append(conv)
        if len(out) == count:
            break
    if count and len(out) < count:
        raise ValueError((task, len(out), count))
    return out
