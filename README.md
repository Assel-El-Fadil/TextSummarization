# Automatic Text Summarization

A deep learning mini-project comparing Lead-3, an LSTM with attention, and a fine-tuned T5-small model on English news articles.

## Project status

Repository skeleton. Implementation, training, evaluation and the Gradio demo are planned in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). The module files are placeholders.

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
