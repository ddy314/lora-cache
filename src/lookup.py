"""Two lookups in the ten-page HotpotQA distractor pool. Nothing external is invoked."""

import json
import random
from dataclasses import dataclass

from src.corpus import DATA, parquet, tool_prompt
from src.judge import parse_call

SCHEMA = [
    dict(
        type="function",
        function=dict(
            name="read_page",
            description="Retrieve a page from the index by its exact title.",
            parameters=dict(
                type="object",
                properties=dict(
                    title=dict(type="string", description="An exact page title from the index.")
                ),
                required=["title"],
            ),
        ),
    )
]


@dataclass
class Example:
    uid: str
    question: str
    answer: str
    titles: list
    pages: list
    supports: list

    def prompt(self):
        titles = "\n".join("- " + t for t in self.titles)
        user = (
            f"Question: {self.question}\n\nPage index\n{titles}\n\n"
            "Which page will help answer the question? Call read_page once with its exact title. You will get a second lookup after seeing the page."
        )
        return tool_prompt(SCHEMA, user)

    def lookup(self, text, previous=None):
        obj = parse_call(text)
        args = obj.get("arguments", {}) if obj and obj["name"] == "read_page" else {}
        title = args.get("title")
        if set(args) != {"title"} or title not in self.titles:
            return 0, "Error. The call must give one exact title from the index."
        num = 1 + self.titles.index(title)
        if num == previous:
            return num, "This page has already been read."
        return num, self.titles[num - 1] + "\n" + self.pages[num - 1]

    def response(self, content, first):
        if first:
            user = "Call read_page once more to get the missing evidence. Choose a different page."
        else:
            user = f"Question: {self.question}\nUse the evidence above. Return only the short answer, without explanation or further calls."
        return (
            "\n<|im_start|>tool\n" + content + "<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n"
        )


def sample(count, seed=3358):
    common = json.loads((DATA.parents[1] / "configs/common.json").read_text())["tasks"]["qa"]
    excluded = {x[0] for x in common}
    xs = parquet("hotpot", "validation")
    random.Random(seed).shuffle(xs)
    out = []
    for x in xs:
        if x["id"] in excluded:
            continue
        titles = x["context"]["title"]
        pages = ["".join(p) for p in x["context"]["sentences"]]
        supports = sorted(set(x["supporting_facts"]["title"]))
        if (
            len(titles) != 10
            or len(set(titles)) != 10
            or len(supports) != 2
            or not set(supports) <= set(titles)
        ):
            continue
        out.append(
            Example(
                x["id"],
                x["question"],
                x["answer"],
                titles,
                pages,
                [titles.index(t) + 1 for t in supports],
            )
        )
        if len(out) == count:
            break
    assert len(out) == count
    return out
