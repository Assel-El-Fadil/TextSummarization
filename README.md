# Automatic Text Summarization

A deep learning mini-project comparing Lead-3, an LSTM with attention, and a fine-tuned T5-small model on English news articles.

## Project status

Data preparation and exploratory analysis are implemented. Model training, evaluation and the Gradio demo remain planned in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Layout

- `src/textsummarizationnn/` — application modules
- `tests/` — automated tests
- `artifacts/splits/` — reproducible split manifests
- `artifacts/runs/` — local training outputs and checkpoints
- `reports/` — figures and final report

## Files to keep in Git

| File | Purpose |
| --- | --- |
| `pyproject.toml` | Project metadata, dependencies and command entry point |
| `uv.lock` | Resolved dependency versions for reproducible installs |
| `.python-version` | Preferred Python version for uv |

Commit all three files. Keep `.venv/` and local caches out of Git. Each teammate creates their own environment.

## Laptop setup

### 1. Install uv

Install Git and uv first. Use the command for your operating system from the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

Windows PowerShell

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS or Linux terminal

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal if `uv` is not found, then check the installation.

```text
uv --version
git --version
```

### 2. Clone and install

Replace `YOUR_REPOSITORY_URL` with the team's repository URL. Run these commands in PowerShell or a macOS/Linux terminal.

```text
git clone YOUR_REPOSITORY_URL TextSummarizationNN
cd TextSummarizationNN
uv sync --locked
```

uv reads `.python-version`, downloads a compatible Python if needed and creates `.venv`. The first install needs internet access and may download large PyTorch packages. No manual environment activation is needed for `uv run`.

### 3. Verify the environment

```text
uv run --locked python --version
uv run --locked python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
uv run --locked textsummarizationnn
```

The last command currently prints a greeting. CUDA may show `False` on laptops without a supported NVIDIA GPU. CPU execution is suitable for basic checks, while training may require a GPU.

### 4. Run the project

The repository is currently a skeleton. Training, evaluation and Gradio launch commands in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) will become available as the modules are implemented. Once available, run them through `uv run --locked` from the repository root.

### 5. Stay up to date

After pulling changes, sync the environment again.

```text
git pull
uv sync --locked
```

To add a dependency, use `uv add PACKAGE_NAME` and commit the updated `pyproject.toml` and `uv.lock` together. If `--locked` reports an outdated lockfile, check whether the dependency changes were committed together.

Large datasets and checkpoints are excluded from Git. Before submission, provide the trained weights separately with retrieval instructions and checksums.

## Prepare and explore data

After `uv sync --locked`, run from the repository root.

```bash
uv run --locked python -m textsummarizationnn.data --dataset cnn_dailymail --limit 6000 --seed 42
uv run --locked python -m textsummarizationnn.data --dataset xsum --limit 6000 --seed 42
uv run --locked python -m unittest discover -s tests
```

The first preparation downloads the selected dataset from Hugging Face and needs internet access and disk space. Each run samples the official training pool, removes empty and duplicate articles, then uses scikit-learn for an 80/10/10 split. This is a custom split and differs from the official benchmark. Counts can vary slightly after cleaning and rounding.

Prepared text is written to `data/<dataset>/`, shared IDs and the dataset revision to `artifacts/splits/<dataset>.json`, and training-only statistics and length plots to `reports/<dataset>/`. All models should use `load_split` from `textsummarizationnn.data`. Preparing again overwrites the local split files and manifest. Commit the manifest to share the split and keep the generated text local. Review dataset terms before redistributing content.

## Lead-3 baseline

Install NLTK's English sentence tokenizer data once:

```bash
uv run python -c "import nltk; nltk.download('punkt_tab')"
```

Generate validation and test baseline predictions from the saved full splits:

```bash
uv run --locked python -m textsummarizationnn.models --dataset cnn_dailymail --split validation
uv run --locked python -m textsummarizationnn.models --dataset cnn_dailymail --split test
```

Predictions are written to `artifacts/runs/cnn_dailymail/` as JSONL rows with the shared record ID, reference and Lead-3 summary.

## LSTM with attention

The default is a reproducible 30,000-record subset drawn from the full training split. Validation and test remain unchanged. The command plots training and validation loss after training and prints the article, model summary, reference, and source vocabulary coverage for validation item 1. It then prompts for more one-based validation indices until you enter `0`. Choose the initial item with `--example-index`.

```bash
uv run --locked textsummarizationnn --dataset cnn_dailymail --epochs 1 --train-records 128 --batch-size 8 --example-index 15
```

Train on the full training and validation splits with the planned defaults:

```bash
uv run --locked textsummarizationnn --dataset cnn_dailymail --example-index 15
```

The current LSTM run uses a 30,000-token vocabulary, a 400-word source limit, and coverage loss with weight 1.0. Coverage loss penalizes attention that repeatedly assigns weight to source positions already attended during earlier summary steps. A larger source limit may increase memory use. If CUDA runs out of memory at batch size 128, restart with `--batch-size 64`.

Training writes `best.pt`, `latest.pt`, and a `final.pt` copy of the best validation checkpoint, plus `vocab.json`, per-epoch loss history, and `learning_curves.png` under `artifacts/runs/cnn_dailymail/lstm/`. Inference loads `final.pt`. Use `--no-show` to save the chart without opening a plot window. Generate LSTM predictions using the saved checkpoint:

Using the observed full-split timing of 6–8 hours per epoch, 30,000 records are estimated at roughly 40–50 minutes per epoch if runtime scales approximately with record count. The estimate needs confirmation from the first subset epoch.

The training and validation loops show batch-level progress bars with current epoch and total epochs. Full training uses about 8,973 batches per epoch at batch size 32 on the current 287,113-record training split.

```bash
uv run --locked python -m textsummarizationnn.models --predict-lstm --dataset cnn_dailymail --split validation
uv run --locked python -m textsummarizationnn.models --predict-lstm --dataset cnn_dailymail --split test
```

The CNN/DailyMail parquet shards are expected in `data/`: three `train-*-of-*.parquet` files, one validation file and one test file. The command reads those local files directly and does not contact Hugging Face:

```bash
uv run --locked python -m textsummarizationnn.data --dataset cnn_dailymail --parquet-dir data
```

The loader uses all rows in each downloaded partition as provided. The three train shards are the training split, the validation parquet is validation, and the test parquet is test. No resampling or repartitioning occurs. Empty rows are reported and skipped. The manifest records the source filenames and retained counts. Keep the large source files local because `data/` is excluded from Git.

## Pointer-generator experiment

The original attention LSTM remains available with `--model lstm`. Train the pointer-generator separately with the same data subset and settings:

```bash
uv run --locked textsummarizationnn --dataset cnn_dailymail --model pointer --train-records 30000 --batch-size 128 --source-max 400
```

Its checkpoints and vocabulary are stored under `artifacts/runs/cnn_dailymail/pointer_generator/`, separate from the baseline. To inspect the pointer-generator during or after training, use the same validation review entry point with `--model pointer`. See [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) for layer dimensions, coverage behavior, and the diagram.

To interactively inspect the latest completed pointer-generator epoch on validation:

```bash
uv run --locked python test_latest_pointer.py
```

It displays validation example 1 first, then accepts one-based indices until 0 is entered. It loads the checkpoint once, so inspecting several examples does not reload the model each time.

To inspect summaries from the latest fully completed LSTM epoch while training continues, run:

```bash
uv run --locked python test_latest_lstm.py
```

The reviewer loads `latest.pt` once, prints its epoch and vocabulary size, then lets you inspect validation examples until you enter `0`. The checkpoint is updated at the end of each epoch, so the in-progress epoch is not included.
