# Sharing a history with PEFT

A conversation consists of token blocks. One adapter writes each block, and a later adapter can continue the conversation without converting the tokens already stored. All participants must share the **same frozen checkpoint, tokenizer, positions, attention layout and conversation**. An adapter trained for a different backbone needs its own bank.

The examples use a single active request. The model runs in evaluation mode on one device with full causal attention. The code supports dense Qwen2, Qwen3 and Llama-family projections in the tested Transformers layout. It uses neither quantized modules nor sliding windows. Keep the input LoRAs unmerged.

## Install the library

The examples below run from a source checkout. To use just the library in your own model environment, install from the checkout with `python -m pip install .`, or install the [release wheel](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/value_frames-0.1.0-py3-none-any.whl). Start with a PyTorch build matched to your device. The following command adds the PEFT dependencies as well.

```sh
python -m pip install 'value-frames[peft] @ https://github.com/ddy314/lora-cache/releases/download/v0.1.0/value_frames-0.1.0-py3-none-any.whl'
```

## Run the small example

Start with the [model environment](reproduction.md#model-environment) and a source checkout. Use `bash examples/quickstart.sh` for a CUDA GPU with bfloat16, or `bash examples/quickstart.sh cpu` for the smallest run. The [script](../examples/quickstart.sh) fetches Qwen2.5 0.5B Instruct, SQuAD and the single-turn portion of Hermes. The download is about 1 GiB. Every run creates a separate directory under `tmp`. The script prints the path at the end.

First the script trains a tool expert and a reading expert. It fits a frame for each against the original backbone on [three short examples](../examples/blocks.jsonl). Then it demonstrates two ways of sharing a cache.

1. Load the reading expert after the prompt is already in memory. Switch to it, generate an answer, and switch back to the initial expert. Check that every earlier key and value stayed in place.
2. Reload both experts as compiled PEFT adapters. Hand over a notice before the user asks a question about it. Verify the occupied prefix again after generation.

This is a short functional test. It uses 16 training steps of four examples per expert on GPU and two single-example steps on CPU. Use the [full training and calibration procedure](reproduction.md#training-and-calibration) to repeat the paper's measurements.

## Try it in Colab

[Open the tutorial in Colab](https://colab.research.google.com/github/ddy314/lora-cache/blob/v0.1.0/examples/handoff.ipynb). The [notebook](../examples/handoff.ipynb) reconstructs the paired result on a CPU. To run inference, select a GPU runtime and set the first cell to `small` or `public-7b`. The latter lets you edit the notice and question in a separate cell.

For the small example alone, paste the following into one code cell of a fresh [Colab notebook](https://colab.research.google.com/). Choose an L4 or another bfloat16 GPU. The example uses the runtime's PyTorch installation and a local copy of the model libraries. It does not mount Drive.

```bash
%%bash
set -euo pipefail
git clone --depth 1 --branch v0.1.0 https://github.com/ddy314/lora-cache.git
cd lora-cache
python -m pip install -q --no-deps --target .demo-libs \
    transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.2 \
    peft==0.18.1 accelerate==1.14.0 safetensors==0.8.0
PYTHONPATH="$PWD/.demo-libs" bash examples/quickstart.sh
```

To try a different document, open a terminal in the repository root and set `RUN` to the printed directory above. In Colab put the commands in a new `%%bash` cell after `cd lora-cache` and `export PYTHONPATH="$PWD/.demo-libs"`.

```sh
python examples/compiled_handoff.py --writer "$RUN/compiled/tool" \
    --reader "$RUN/compiled/qa" --document notes.txt \
    --question "When does the office close?" --verify
```

## Compare two public 7B adapters on your own text

From the repository root in the [model environment](reproduction.md#model-environment), use a bfloat16 GPU with about 24 GiB of memory. The following downloads roughly 14.5 GiB of pinned model files and runs the tool-to-reading handoff without any training.

```sh
python scripts/fetch.py q7 tool rag
python -m examples.compare
```

A station notice changes a departure platform. The tool adapter processes the notice. After the handoff the reading adapter receives a question about the new platform. Replace both inputs to try another case.

```sh
python -m examples.compare --document notice.txt \
    --question "When does the ticket office open?" --export tmp/station
```

Use a UTF-8 file with the document alone. The program supplies the question and chat template. Each of the four runs starts with an empty cache. `replay` reads everything again with the reader, `raw` keeps the writer's cache, `hooks` uses explicit value frames and `compiled` uses the same maps in standard PEFT weights. All three reuse paths check every stored key, value and memory address.

The first two columns compare **the first prediction** with replay using KL in millinats and total variation in percent. Exact compares the entire greedy sequence through the first stop token or the output limit (16 tokens by default). Two methods can print the same answer with quite different first-token distributions.

The three [short calibration examples](../examples/blocks.jsonl) and rank ceiling of 64 keep this small. Use `--blocks my-calibration.jsonl` to fit on your own text. The [full experiment](reproduction.md#training-and-calibration) uses two larger collections. The optional `--export` saves ordinary `writer` and `reader` weights under a new directory. Without it the compiled copies are temporary.

## Run an existing export

The [standalone PEFT example](../examples/compiled_handoff.py) needs two exported adapters, the matching base and the ordinary model libraries. If you have the separate `q05-peft.zip` bundle from a full fit, run these commands inside its extracted folder. It includes the exported tool, reading and SQL adapters. Fetching the base requires internet access and `curl`.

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

From a source checkout, install the [model environment](reproduction.md#model-environment). Use your own matching model and adapters, the `tmp/models` folders inside a quickstart run, or the models from the full training procedure. The commands below assume the original project layout.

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
