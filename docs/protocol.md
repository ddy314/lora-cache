# Single-handoff protocol

This is the design lock for the common test pool. It records the choices made with development data before running the common pool. It is a local protocol, without external registration.

## Target

An unmodified LoRA expert would start by replaying all tokens. Measure the cost of preserving its behavior when another expert has already processed the prompt and the new expert has to answer. A single prompt is the paired unit. The writer sees everything through the user turn and its trailing newline. The reader first sees the assistant role marker, then generates its own answer. A new recipient need not be known when the prefix is written.

## Calibration and development

* Use the first 64 of 72 shuffled 512-token blocks from SQuAD contexts, BoolQ passages and Hermes tool descriptions, all from training data. Use 120 probe positions per block with suffix gaps from 0 to 31. The last eight blocks are for development. Use a second collection of 64 unlabeled prompts per task from BoolQ, Spider train and Hermes. Sample prompts of 64 to 768 tokens with seed 5538. Greedily complete up to 24 tokens with the frozen base. Keep prediction sites from the first assistant role token through the site predicting EOS, or the length cap. Ignore supplied answers.
* For each expert independently, fit against the base in both directions. Divide second moments by the sum of squared foreign attention masses within each collection and head. Mix the two moment tables equally. Use a residual rank of eight per KV head, ridge 0.05 times mean centered variance and an operator-norm safety radius of 0.65. Refit the intercept after radial rescaling. Keys remain as written.
* Selection used packed development blocks on Qwen2.5 0.5B and 7B and a separate small 0.5B generation study on Spider train, CoQA train and BFCL simple. No test item outcome was used to choose the method. Development comparisons may share training sources with calibration. Existing public adapters have uncontrolled training histories.

## Common pool

Run the same prompts on Qwen2.5 Instruct 0.5B and 7B, SmolLM2 Instruct 1.7B and Qwen3 4B Instruct 2507. For each task, permute source rows using Python's Random(27419), keep the first occurrence of each distinct prompt hash, and take the first 512 eligible rows. Require 64 to 3,072 tokens under every tokenizer. Use Spider validation, HotpotQA distractor validation, and BFCL v3 live_multiple with one user message and an answer matched by ID. The ID and prompt digest list is in `configs/common.json`. Check that each supplied answer passes the local grader before running a model.

Cycle writers in the frozen prompt order among every other adapter on that backbone. For 7B, the five adapters, in order, are tool, sql, rag, call and sql2. The first three are the respective readers. For the controlled banks use tool, sql and qa, each reading its own task. No generated output selects a writer or a task. The common pool tests handoff fidelity under controlled routing. Multi-turn role schedules and serving times are separate experiments.

## Conditions

| Key | Stored history or operation |
|---|---|
| native | Full reader replay, the reference |
| raw | Direct use of writer keys and values |
| tail32 | Recompute the final 32 prefix tokens under the reader over the unmodified earlier history |
| pre | Apply the reader's key and value projections to the writer's normalized layer inputs |
| neutral | Use unadapted base keys and values from a separate forward pass |
| rebase | Apply the reader's projections to the base layer inputs |
| matched | Token regression with the same calibration prompts, rank, regularization rule and inverse cap as the proposed method |
| r8 | Fit to attention reads on packed text alone |
| frame | The proposed mixed calibration |
| self | Re-encode and read the reader's own prefix using its fitted frame to measure numerical drift |

The projection baselines implement the information available to PreLRShared and ReBaseShared in a one-handoff setting. They do not reproduce a serving kernel. Apply key normalization and rotary position encoding after projection when required by the architecture. Use the same attention implementation within a batch. Generate independently, then condition every method on the same greedy reference path. Verify that the stored prefix bytes have not changed.

## Endpoints

Primary endpoint is KL(reference || method) in nats per prediction, averaged within the reference answer including the EOS decision, then equally across prompts. The primary contrast is frame vs raw. For a pooled estimate give each of the twelve model-task cells equal weight. Also show total variation, argmax changes, full greedy token identity including EOS, task scores and per-cell outcomes. Report direct task quality separately from imitation. Use a paired nonparametric bootstrap, matching the common prompt across backbones and resampling separately by task. Also check resampling by database or tool family, retaining prompts within each resampled cluster. The designs describe these checkpoint banks, without inference to a population of all LoRAs.

Generate at most 96 tokens for SQL, 32 for QA and 112 for tool use. Compare SQLite result multisets on the original database, enforcing row order for gold queries containing ORDER BY. Score QA with normalized short-answer token F1 and exact match. For tool use, check one JSON function name and its arguments against listed choices, allowing omitted arguments where an empty string is a choice. Use the local grader, not official leaderboard scores. No tool calls are executed.

## Evidence retrieval with live feedback

This follow-up fixes a fresh pool after the first 0.5B single-handoff results. Use a disjoint, seeded HotpotQA validation sample with exactly ten distinct candidate titles and two supporting titles. With seed 3358, take the first 256, leaving later examples for development. An initial pilot used numerical page IDs and the 0.5B model tended to request pages 1 and 2 regardless of the question. Request exact titles instead. Require two sequential decisions, each a single JSON tool call. Return the actual article text to the session or a fixed error if invalid. A duplicate response supplies no new evidence. Retain failed calls when computing all metrics.

The first tool adapter makes one shared initial call. The 7B run then switches to the independently sourced second tool adapter, then to the retrieval QA adapter. On 0.5B the middle reader is the base. Compare replay before each new role, raw reuse, and value frames, letting the methods follow their own second choice and answer. Keep 48 tokens per call and 32 tokens for the final answer. Measure retrieval of both supporting pages, answer F1, second-choice agreement and full answer agreement with replay. This is a custom interactive task using the local article pool.
