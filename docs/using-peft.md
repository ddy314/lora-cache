# Sharing a history with PEFT

A conversation consists of token blocks. One adapter writes each block, and a later adapter can continue the conversation without converting the tokens already stored. All participants must share the **same frozen checkpoint, tokenizer, positions, attention layout and conversation**. An adapter trained for a different backbone needs its own bank.

The examples use a single active request. The model runs in evaluation mode on one device with full causal attention. The code supports dense Qwen2, Qwen3 and Llama-family projections in the tested Transformers layout. It uses neither quantized modules nor sliding windows. Keep the input LoRAs unmerged.

## Run the small example

The [standalone PEFT example](../examples/compiled_handoff.py) needs two exported adapters, the matching base and the ordinary model libraries. If using the separate `q05-peft.zip` bundle, run these commands inside its extracted folder. It includes the exported tool, reading and SQL adapters. Fetching the base requires internet access and `curl`.

```sh
python -m pip install -r requirements.txt
python scripts/fetch.py q05
python examples/compiled_handoff.py --verify
```

The tool adapter reads a notice. The reading adapter receives the question after the notice is already cached. The optional verification makes a CPU snapshot of every occupied cache entry before the switch, then checks both the values and the storage addresses. With a local UTF-8 document you can ask another question.

```sh
python examples/compiled_handoff.py --document notes.txt \
    --question "Where does the conference take place?" --device cpu
```

The checkpoint contains a PEFT bias on each added output factor. PEFT can warn that a bias-free base layer cannot absorb the adapter when merging. Keep these as **resident, unmerged adapters** and use `set_adapter`. The example requires support for `lora_bias`, `rank_pattern` and `alpha_pattern`. It does not require the `value_frames` package at inference.

## Fit one new expert

From a source checkout, install the [model environment](reproduction.md#model-environment). For an example with local source adapters unpack `q05-demo.zip` in the project root, then fetch `q05`. You can also use your own matching model and adapters.

Prepare one JSON object per line with string fields `prefix` and `suffix`. The boundary should be where another expert might take over. Both sides need at least one token. Include any chat delimiters you would normally pass to the model. No answer labels are required. The three short [example records](../examples/blocks.jsonl) are for checking the interface. Use representative material to learn a useful map.

```sh
python examples/calibrate_peft.py \
    --base tmp/models/q05 --adapter tmp/models/q05-qa \
    --input examples/blocks.jsonl --out tmp/demo/reader.safetensors \
    --ceiling 64 --compile tmp/demo/reader
```

Repeat with `q05-tool` and two fresh output paths for the writer. Pass those two export directories as `--writer` and `--reader` to the standalone example. With `--second` you can give another collection equal weight regardless of its number of queries. The paper uses a packed-text stream and a chat stream with base-generated continuations. Its batch programs reconstruct both from pinned inputs.

To use the package directly, start with an eval-mode `PeftModelForCausalLM` whose adapters are already loaded. A `Block` contains an unpadded `torch.long` tensor shaped `[batch, length]` and one cut shared by that batch. The model samples query positions starting at the cut, at intervals of `stride`.

```python
from value_frames import Block, calibrate_budgeted, compile_adapter

observations = [Block(ids, cut=96, stride=4)]  # ids has more than 96 tokens
plan = calibrate_budgeted(model, "reader", observations, ceiling=64)
plan.values.save("reader.safetensors")
ranks = compile_adapter(model, "reader", plan.values, "reader-peft", rank=plan.ranks)
```

The ceiling covers the value and output ranks of each layer, including the input adapter. The allocator accounts for grouped query heads. Other trained projections retain their ranks. The implementation chooses among ranks zero through eight per KV head by default. `calibrate` instead gives every head the same maximum rank. Always compile to a new directory.

## Keep explicit frames for late arrivals

You can also use ordinary adapters with a small external map. The [two-switch example](../examples/peft_handoff.py) loads the second adapter **after** the first has finished writing. It checks that the earlier rows remain unchanged, switches back and restores the original active adapter on exit.

```sh
python examples/peft_handoff.py
```

The equivalent interface for two already loaded experts is

```python
from value_frames import Session

with Session(model, capacity=8192) as history:
    history.admit("writer", "writer.safetensors")
    history.append(document_ids, "writer")
    history.admit("reader", "reader.safetensors")
    logits = history.append(question_ids, "reader")
    first_token = logits.argmax(-1, keepdim=True)
    logits = history.append(first_token, "reader")
```

Use one unpadded row of input IDs per append. `capacity` counts the document, question and generated tokens together. An omitted adapter selects the unadapted backbone. The context installs hooks and temporarily owns the model. Do not share that model with another request while the session is active. Do not apply the hooks to exported adapters. An exported adapter already contains the two transforms.

## What to check before using it

Keep each explicit map paired with the exact adapter revision that produced it. Fit another map if that expert changes. Check your own tasks against full replay and direct reuse, including cases where the original answer passes. A closer distribution can preserve bad answers as well as good ones. Instances with different access permissions must never be given each other's history.
