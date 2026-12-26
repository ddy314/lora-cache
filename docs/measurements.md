# Reading the measurements

There are 1,536 questions, four backbones and ten ways to answer each question. A single handoff is one question on one backbone. It contributes ten rows to the main Parquet tables. This is why 61,440 generated answers give 6,144 paired comparisons. The papers, scripts and interactive plots use the same files.

## A short independent calculation

From the project root with PyArrow installed, the following calculation uses only the archived prediction traces and exact-match flags. It does not call the project's statistical functions.

```sh
python - <<'PY'
from collections import defaultdict
from statistics import fmean
import pyarrow.parquet as pq

pairs = defaultdict(dict)
for bank in ("q05", "sm17", "q4", "q7"):
    tab = pq.read_table(f"evidence/{bank}/main.parquet",
        columns=["task","uid","method","kl_trace","same"],
        filters=[("method", "in", ["raw","frame"])])
    for r in tab.to_pylist():
        pair = pairs[bank, r["task"], r["uid"]]
        assert r["method"] not in pair
        pair[r["method"]] = (fmean(r["kl_trace"]), r["same"])

assert len(pairs) == 6144 and all(len(z) == 2 for z in pairs.values())
a, b = (fmean(z[m][0] for z in pairs.values()) for m in ("raw", "frame"))
print(f"{1000*a:.2f} to {1000*b:.2f} millinats, {100*(1-b/a):.1f}% lower")
print(sum(z["frame"][1] - z["raw"][1] for z in pairs.values()), "extra matches")
PY
```

The result is 47.18 to 17.05 millinats, a 63.9% reduction, and 763 extra matches. Taking a mean over the traces **before** averaging the questions gives short and long answers equal weight. To weight each token equally instead, sum `kl_sum` and divide by the sum of `n` within a method. The [cell summaries](../reports/cells.csv) contain both versions.

## Keys, columns and units

The four folders `q05`, `sm17`, `q4` and `q7` correspond to Qwen2.5 0.5B, SmolLM2 1.7B, Qwen3 4B and Qwen2.5 7B. Pair within one file by `(task, uid)`. Across models `sha` checks the same prompt. Use `index` to recover the order in the [prompt manifest](../configs/common.json). The split between training examples, calibration and evaluation is described in the [protocol](protocol.md).

| Columns | Meaning |
| --- | --- |
| `writer`, `reader`, `tokens` | Expert names and number of prompt tokens including the assistant cue consumed by the reader |
| `cluster` | Database, set of candidate tool names or question ID, for cluster resampling within task |
| `steps`, `eos` | Length of this method's greedy output and whether it reached its stop token |
| `same` | Entire greedy token sequence identical to replay, including its end decision |
| `text_hash` | SHA-256 over the prompt digest, a newline and the decoded, stripped answer, before grading |
| `score` | Tool call correctness, SQL execution correctness, or reading F1 in [0,1] |
| `valid`, `name`, `em` | Executable SQL or parseable tool call, accepted tool name and reading exact match, respectively. Inapplicable entries are null. |
| `n`, `kl_trace`, `tv_trace`, `flip_trace` | Number of scored replay predictions and the per-position KL in nats, total variation and argmax disagreement |
| `kl`, `tv`, `flip` | Per-answer means of the three traces. `first_*` is the first position. `any_flip` checks whether any argmax differs. |
| `short_*` | Only in the longer SQL study. Grade and stopping information at the earlier cut of the same generation |

The distributions compare a common continuation. The task score and `same` use each method's own generation. Equal decoded strings can have different token sequences. A near tie can also resolve differently when the continuation is scored in parallel.

## Decoding the method names

| Key | How the reader gets its prefix |
| --- | --- |
| `native` | Full replay by the reader |
| `raw` | Writer keys and values unchanged |
| `tail32` | Recompute the final 32 prefix tokens with the reader |
| `pre` | Apply the reader's key and value projections to writer states |
| `neutral` | Use an additional pass of the unadapted base |
| `rebase` | Apply reader projections to base states |
| `matched` | Fit frames on individual token values using both calibration sources |
| `r8` | Fit on attention outputs using packed text alone |
| `frame` | Fit on attention outputs with both packed text and chat |
| `self` | Use the reader as its own writer through the shared coordinates |

## Following a result into the appendix

Each `studies.json.gz` file contains one JSON object. Open one with `gzip.open` and `json.load`, or use [analysis/records.py](../analysis/records.py). The [estimates](../reports/estimates.json) preserve the signs used by the analysis. A change in KL stored as frames minus raw is negative when frames help. A KL *reduction* is positive when they help.

| Question | Records to inspect |
| --- | --- |
| Which comparisons concern single switches? | `main.parquet`, plus `intervene`, `ordered` and `capacity` (0.5B only) in the JSON for the prescribed continuations |
| Who stored the opening block? | `audited-dialogue` and `audited-alternate`. Join by dialogue and turn using `paired_roles`. On 0.5B, the first letter of a `history` cell names the current read, the second the earlier trajectory. |
| Did a change to an earlier tool call matter? | `lookup` for the initial 256 questions and `feedback` for the separate 512 on 0.5B. See [the recovery test](feedback.md) for which call and cache generated each answer. |
| Where does the SQL gap arise? | `long-sql.parquet` and `long-sql2.parquet` next to `long-base.parquet`. See [the paired budget analysis](sql-budget.md). |
| What happens as the rank changes? | On 0.5B, `ceiling.parquet` holds full generations under both allocation rules. `limited` uses short probes. `compiled64` checks the exported weights. Both endpoint banks include the rank choices in `compression`. |
| What is timed? | `time` holds the reference decoder trials. `peft-time` repeats one delayed question. `peft-documents` times four paths on 64 distinct documents. |
| Which runs vary the training? | [replications](../replications) holds the frozen check, a retraining with the original seed and three [changes of training seed](seeds.md). |

The archive contains numbers, identifiers and digests. To change a grader or inspect generated answers, follow the [inference instructions](reproduction.md#training-and-calibration) to regenerate the text.
