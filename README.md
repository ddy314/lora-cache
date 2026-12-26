# One KV Cache for Many LoRA Experts

**Daoyu Dong** · University of Electronic Science and Technology of China · Research preprint

[Paper](artifacts/one-kv-cache.pdf) · [ICLR format preview](artifacts/iclr-preview.pdf) · [Open in Colab](https://colab.research.google.com/github/ddy314/lora-cache/blob/v0.1.0/examples/handoff.ipynb) · [中文导读](README.zh-CN.md) · [Code and measurements](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/one-kv-cache.zip) · [Interactive results](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/explorer.html) · [Python wheel](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/value_frames-0.1.0-py3-none-any.whl) · [PEFT examples](docs/using-peft.md) · [Reproduction](docs/reproduction.md)

An agent reads a long document. A second agent calls a tool. A third, chosen only after the tool replies, must answer a question about the document. If the three are LoRA adapters on one language model, can they use one cache even though each would have written it differently?

![Two experts write to the same history and a third reads the pooled values. Agreement with replay improves on each of four backbones.](artifacts/figures/overview/overview.png)

**Value frames** give each expert an invertible change of coordinates. It writes ordinary keys and converts its values into shared coordinates. The next expert converts the output of attention once per query head, however many writers contributed. Switching leaves all occupied cache entries in place. An additional expert can be calibrated against the base without access to the other adapters.

## What survives the switch?

We compare against a fresh run of the receiving expert on the entire history. The [same 1,536 requests](configs/common.json) for tool use, database queries and reading are evaluated on four backbones with fourteen adapters. Across 6,144 handoffs, mean next-token KL from replay falls **63.9%** relative to direct reuse (paired 95% interval 60.6–66.7%). The share of complete answers identical to replay rises from **56.4% to 68.8%**, or 763 additional matches.

| History available to the reader | KL from replay, millinats ↓ | Exact answer agreement ↑ |
| --- | ---: | ---: |
| Raw cache of the previous expert | 47.18 | 56.4% |
| Recompute the last 32 tokens | 24.69 | 61.7% |
| Fit maps to individual values | 25.11 | 66.5% |
| **Fit maps to what attention reads** | **17.05** | **68.8%** |

**Different training samples.** On the original 0.5B bank, KL falls by 59.3%. With [three further training seeds](reports/training-seeds.csv), the reduction is 48.4–49.2% and agreement rises by 8.9–9.6 percentage points. These repeats use the same test requests and are separate from the main comparison.

**Who wrote the passage matters.** In paired CoQA conversations we change only the first writer. When a 7B reader inherits the passage, frames reduce KL by 44.9 millinats. When it wrote the same passage itself, the reduction is 1.3. The difference is 43.6 millinats (95% interval 31.7–56.6).

**The task can reward a different answer.** On the first 7B SQL specialist, frames lower KL on all 512 queries. At 96 tokens, raw reuse fixes 93 of the reader's mistakes while frames fix 53. In a [follow-up at 256 tokens](reports/sql-budget.csv), raw reuse still answers 38 more queries correctly. Changing the SQL specialist changes the result. With the second reader, frames answer seven more queries correctly, a small and uncertain difference. The [task results](reports/cells.csv) separate agreement with replay from solving the task.

**When an action changes the next input.** A tool expert requests a page, another expert gets one more attempt, and a third answers. On 256 HotpotQA questions, the first 7B expert makes 152 requests that the interface rejects. After these failures, the second expert finds supporting evidence once with raw reuse and 28 times with frames. This is exploratory. With a different set of experts at 0.5B, the corresponding counts are 13 and 14 on 102 failures from [512 fresh questions](docs/feedback.md).

## How long does the next expert wait?

We put an 8,213-token document in memory, then asked a question the writer had never seen. On one L4 with Qwen2.5 7B and resident PEFT adapters, compiled frames took **127 ms** from handoff to the first token. Replaying the document took **4,109 ms**. Raw reuse took **128 ms**. All three use the standard Transformers static cache.

![A switch after a stored prefix and the full cost from document upload to 16 output tokens.](artifacts/figures/serving/serving.png)

That 32.4× ratio applies once the document is in memory. Including the initial write and 16 generated tokens, median time falls from 9.46 to 5.50 seconds, a **1.72×** speedup. These are medians of eleven rounds on one request. The [PEFT comparison](docs/using-peft.md#compare-two-public-7b-adapters-on-your-own-text) lets you try another document and question.

Across **64 documents** from 4,347 to 14,876 tokens, median time from handoff to the first token is 3,999 ms with replay and 128 ms with compiled frames. Compared with raw reuse, first-token KL falls from 219.6 to 138.5 millinats. The difference in answer F1 is uncertain.

## Try a handoff

The [walkthrough](examples/handoff.ipynb) opens with a CPU calculation of the main results. In [Colab](https://colab.research.google.com/github/ddy314/lora-cache/blob/v0.1.0/examples/handoff.ipynb), select `small` to train two demonstration adapters or `public-7b` to try the handoff on a document of your own.

For a four-turn numerical example with no model downloads, install NumPy and run `make demo`. For a real 0.5B handoff, install the [model dependencies](requirements-models.txt) and run `bash examples/quickstart.sh` on a bfloat16 GPU or `bash examples/quickstart.sh cpu`. This downloads about 1 GiB, trains two small adapters from public data and checks both the explicit and compiled paths. A [Colab cell](docs/using-peft.md#try-it-in-colab) runs the same example.

**Try the public 7B adapters without training.** On an L4 or similar GPU the [four-way comparison](docs/using-peft.md#compare-two-public-7b-adapters-on-your-own-text) prints each answer, its first-token divergence from replay and whether all generated tokens match. Supply your own document with `--document` and ask a delayed question with `--question`.

```sh
python scripts/fetch.py q7 tool rag
python -m examples.compare
```

To use an existing PEFT model and two separately calibrated frame files, run `python -m pip install .` in the model environment. The following uses a single unpadded sequence on one device.

```python
from value_frames import Session

with Session(model, capacity=8192) as history:
    history.admit("tools", "tools.safetensors")
    history.append(document_ids, "tools")
    history.admit("reader", "reader.safetensors")
    logits = history.append(question_ids, "reader")
    first_token = logits.argmax(-1, keepdim=True)
```

The [PEFT guide](docs/using-peft.md) covers fitting new maps, choosing a rank limit and compiling the transforms into the LoRA weights. The [compiled example](examples/compiled_handoff.py) uses ordinary PEFT adapters and a single Transformers static cache. Both paths require a common backbone, tokenizer, layout and authorized history. They still scan the prefix in attention.

## Why sharing has limits

Two banks can have identical singular spectra for every linear combination of their projections throughout a factored training problem. Yet one needs 64 value coordinates for exact reads and the other needs 96. The difference lies in which directions the experts need together. The [width argument](paper/width.tex), [spectral constructions](paper/spectra.tex) and [rank budgets for sharing](paper/capacity.tex) come with [numerical checks](tests/test_spectral.py).

## Check the results

After installing the [CPU dependencies](requirements.txt), run the following in the project root.

```sh
make verify test
make analysis tables explorer
```

The [compact measurements](evidence), [reruns from weights and four fresh fits](replications) and [summary files](reports) need no model download. [An independent calculation](docs/measurements.md) recovers the two main results with PyArrow alone. Open the [interactive results](artifacts/explorer.html) locally in a browser. The [reproduction guide](docs/reproduction.md) also covers fresh training, frozen weights, figure generation, and typesetting both versions of the [manuscript](paper/body.tex).

[Citation](CITATION.cff) · [LaTeX source](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/paper-source.zip) · [Evaluation design](docs/protocol.md) · [Public model and data revisions](configs/assets.json)
