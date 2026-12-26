# Reproducing One KV Cache for Many LoRA Experts

Choose a starting point according to the question you want to check.

| Question | Inputs | Entry point |
| --- | --- | --- |
| Can I inspect the main comparison one step at a time? | Python, PyArrow, NumPy and Matplotlib | [Jupyter tutorial](../examples/handoff.ipynb) |
| Does the shared read give the same vector as translating every row? | NumPy | `make demo` |
| Can I reconstruct the reported estimates, intervals and plots? | This repository, CPU | `make reproduce` |
| Does a compiled adapter work in standard PEFT? | Public 0.5B backbone and two training sets | [PEFT guide](using-peft.md) |
| Can I compare all four PEFT paths on my own document? | Two published 7B adapters, no training | [Run the comparison](using-peft.md#compare-two-public-7b-adapters-on-your-own-text) |
| Do the original weights reproduce the generations? | Two parameter bundles, pinned models and task data | [Frozen evaluation](#frozen-evaluation) |
| Does a fresh fit give similar results? | Pinned public assets, CUDA | [Training and calibration](#training-and-calibration) |

## Offline analysis

Run commands in this directory's parent, the project root. The following environment uses Python 3.12. Once dependencies are installed, analysis needs no internet, GPU, PyTorch, checkpoints or benchmark downloads.

```sh
make checksums
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make demo verify test
make analysis tables explorer
```

`make checksums` compares all distributed project files against the release manifest with GNU `sha256sum`. Run it on a fresh copy before rebuilding anything. `make verify` validates the manifests, checks prompt identities and roles, recomputes aggregates from token traces, checks paired interventions, and compares all five 0.5B repetitions to the original run. It also checks the synthetic examples for the width results. Use normal Python, with assertions enabled. Tests for optional GPU or model libraries skip when those dependencies are absent. The English and Chinese views of [the interactive results](../artifacts/explorer.html) run entirely in one local file.

```sh
make figures
make paper preview
```

Figures require Arial, Helvetica, Liberation Sans or Nimbus Sans. The published plots use Arial at their final physical size. [The plotting code](../analysis/graphics.py) also runs the optional [CNS figure kit](https://github.com/daydayup-xq/cns-skills) checks when `cns_figure_kit` is importable. Each published figure has an audit with the SHA-256 digests of its three formats. A rebuild without the kit drops any audit that no longer matches the outputs. The paper already includes the vector artwork and generated tables. To typeset those alone, run `make paper preview` with a full TeX Live installation, `latexmk`, BibTeX and Poppler's `pdftotext` and `pdfinfo`. The two wrappers use the same manuscript. The preview uses the included ICLR style for layout inspection.

`make reproduce` runs the checks, tests, analysis, tables, explorer, figures and both TeX builds in order. `make package` produces a source archive for the paper and a project archive with the measurements. The archives carry their own SHA-256 manifests. The packaging step also updates the project manifest at the root. Regenerating files with different fonts or TeX versions can change their appearance and checksums.

### What is stored

For a small first check, [recompute the headline figures](measurements.md) from the prediction traces with PyArrow. The same guide defines each field and its units.

- [evidence](../evidence) contains per-generation Parquet rows and compressed JSON for calibration, development checks, paired trajectories, timing trials and other interventions. The three SQL follow-ups and the 0.5B rank sweep have separate tables. Each main row contains its task, prompt ID and digest, writer, reader, method, scores and a digest of the decoded text. The arrays of KL, total variation and argmax changes use the same reference path for all methods.
- [replications](../replications) contains five extra 0.5B runs. One uses the archived parameters, one starts from training data with the original seed and three vary the training seed. The [replication](../scripts/replications.py) and [training sample](../scripts/seeds.py) checks compare settings, hashes and measurements.
- [reports](../reports) contains [all estimates](../reports/estimates.json), [cell means](../reports/cells.csv), [paired contrasts](../reports/contrasts.csv), [writer breakdowns](../reports/writers.csv), [directions](../reports/directions.csv), [passing and failing cases](../reports/outcomes.csv), [latencies](../reports/timings.csv) and [replication results](../reports/replications.json). KL uses natural logarithms. Rates are fractions in the analysis files. Latencies are in milliseconds.
- The compact records omit source texts and generated answer strings. To grade responses again, rerun inference and use `scripts/regrade.py` while the strings and task data are present. The archived scores alone cannot establish that the original grading was correct.
- [SQL budget comparisons](../reports/sql-budget.csv) give the effect of the answer limit on the execution gap, with fractions and counts by native stopping behavior. [The analysis plan](sql-budget.md) explains how both cuts use the same generation.
- [Overlap with the unadapted base](../reports/sql-base.csv) partitions the 256-token results by whether the base and the specialist solve each query when run separately. This follow-up is exploratory. The raw and frame columns count correct executions. The next two columns count wins on disagreements. The base text columns count exact matches to the base model's stripped output, including incorrect outputs. Intervals are for raw minus frames within each group, in fractions, resampling questions or databases.

The [main protocol](protocol.md) fixes the common prompt set, primary measure and analysis. Further questions motivated the [return to an earlier writer](round-trips.md), [rank budgets](rank-budget.md), [recovery after a rejected call](feedback.md) and [the rank of an individual transfer](pair-capacity.md). A [crossed-history analysis](history.md) separates the contribution of the current rule from the effect of earlier handoffs. The paired bootstrap resamples prompts within task and retains the same draws across models and methods. It uses 10,000 draws. Dialogue intervals resample complete conversations. The extra 512 lookup questions, the crossed histories, the full rank sweep and the extra directed rank controls use 0.5B. The 7B lookup analysis uses the original 256 questions. The follow-up design notes distinguish the original plans from the measurements in this release.

## Model environment

Use a separate fresh checkout for each evaluation or fit. Use a Linux host with Bash, `curl` and a CUDA device supporting bfloat16. The small models ran on an 8 GiB RTX 4060 Laptop GPU and the larger ones on a 24 GB L4. A model and its data must fit on local disk. Each bank can run independently. Install a PyTorch 2.14 build suitable for the device before the pinned dependencies.

```sh
make checksums
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-models.txt
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m pytest -q tests
```

[The asset manifest](../configs/assets.json) records repository revisions, file sizes and digests. The downloader verifies existing files before using them. Models, datasets and public adapters are obtained from their upstream repositories and retain their respective terms. To check the prompt pool against the source data without downloading model weights, run

```sh
python scripts/fetch.py q05 sm17 q4 q7 --tokenizers-only
python scripts/fetch.py bfcl spider spidersrc db hotpot
python scripts/test_pool.py --models q05 sm17 q4 q7
```

This checks [the 1,536 common prompts](../configs/common.json) and [the 512 recovery questions](../configs/feedback.json), including their order. The main pool filters on length jointly across tokenizers. Do not construct a new pool for each model.

## Frozen evaluation

This optional path requires the original parameter archives. They are kept separately from the public repository. For a fully public run, use [training and calibration](#training-and-calibration) or the [two-adapter example](using-peft.md#run-the-small-example).

Use a fresh project with [the model environment](#model-environment). Extract the separate `adapters.zip` and `controls.zip` archives into the root. The first contains nine trained adapters and fourteen frame files. The second supplies the token and packed-text controls. Public 7B adapters and backbones are fetched at the recorded revisions.

```sh
unzip /path/to/adapters.zip
unzip /path/to/controls.zip
sha256sum -c tmp/adapters.sha256
sha256sum -c tmp/controls.sha256
bash cloud/replay.sh q05
```

Replace `q05` with `sm17`, `q4` or `q7` for the other banks. This checks [the parameter manifest](../configs/parameters.json), runs the ten conditions on the same 1,536 prompts and writes a comparison with the original to `tmp/replay/q05-comparison.json`. Run `python scripts/regrade.py --models q05 --allow-missing` to independently reapply the task graders to the completed main run. The compact CPU analysis remains under `evidence`. This route needs no calibration texts or training.

## Training and calibration

Begin with an empty `tmp` and `results` in a fresh project. Keep the archived `evidence` as the reference. The following builds one complete bank, including the follow-ups for 0.5B. Change `model` for the other banks.

```sh
set -e
model=q05
bash cloud/prepare.sh "$model"
bash cloud/main.sh "$model"
if [ "$model" = q05 ] || [ "$model" = q7 ]; then
    bash cloud/studies.sh "$model"
fi
if [ "$model" = q05 ]; then
    bash cloud/extension.sh "$model"
elif [ "$model" = q7 ]; then
    python scripts/compress.py "$model"
fi
python scripts/regrade.py --models "$model"
python scripts/pack.py --models "$model" --out tmp/rebuilt
python scripts/compare.py "$model" tmp/rebuilt --output "tmp/$model-repeat.json"
```

The preparation step fetches public files, trains the controlled banks or loads the five public 7B adapters, computes calibration moments, exports maps and runs development checks. `cloud/main.sh` runs the fixed common pool. The 1.7B run uses three partitions and requires identical replay records before joining them.

For the two endpoint banks, `cloud/studies.sh` runs dialogues, two live lookups, key and value interventions, directed regressions, repeated switches, delayed questions, timing and PEFT export. It also runs the longer SQL budgets and PEFT document measurements on 7B. On 7B, `scripts/compress.py` constructs the rank menus from the saved moments. On 0.5B, `cloud/extension.sh` checks the original first batch of lookups, runs the additional 512 questions, compares directed fits with matched rank limits, then evaluates compact maps on fixed continuations and free generations. Its final step crosses both live histories and both current read rules on every recorded turn. Keep all intermediate moments and maps until these stages finish.

A single device can run all the banks in sequence. If distributing runs, collect the completed model folders under `results` in one checkout. To compare the entire rerun without overwriting the published results, use

```sh
python scripts/regrade.py
python scripts/pack.py --out tmp/rebuilt
python scripts/verify.py --root tmp/rebuilt
python scripts/analyze.py --root tmp/rebuilt --out tmp/estimates
```

Check the estimates and per-method decoded-text matches on the same prompts. Training and bfloat16 kernels can vary with hardware and software. In the free-generation rank sweep the same four controls also check decoded texts against the original run. A change in the longest generation in a batch can change the shape of a subsequent teacher-forced pass. All paired KL comparisons use the controls measured in their own run. Timing comparisons use the same device and resident adapters.

For a mounted drive, optionally set `DRIVE_DIR` to a writable project-specific directory before running the shell scripts. Completed records written via [the record writer](../src/records.py) are mirrored there. Preserve the local `results`, `tmp/models`, `tmp/frames` and calibration intermediates separately if the runtime is ephemeral. The archive builder includes only the files listed in [its packaging rules](../scripts/package.py).

## Change the training sample

[Three additional 0.5B banks](seeds.md) change example selection, adapter initialization and batch order. The script stages the code, links the common base and task files and creates separate model and result directories under `tmp/seed-*`. It uses the project in the current checkout as the source of the scripts. Run it from the project root with the model environment active.

```sh
for seed in 2203 3203 4203; do
    bash cloud/training-seed.sh "$seed"
done
python scripts/seeds.py --root tmp/rebuilt-replications --out tmp/repeat-analysis
```

The output compares each of the three runs with the original seed 1203 on the identical questions and role assignments, including per-task training ID overlap. `make verify` applies these checks to the archived repetitions and writes [the training sample comparison](../reports/training-seeds.csv).
