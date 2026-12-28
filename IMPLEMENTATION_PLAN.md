# Automatic text summarization with deep learning

## 1. Goal and scope

Build a reproducible English text summarization study and a local Gradio demo. Given a news article, the system returns a short summary. Compare an extractive Lead-3 baseline, a sequence-to-sequence LSTM with attention trained from scratch, and a fine-tuned T5-small transformer. Evaluate factual faithfulness and readability alongside ROUGE.

The proposal is in French, while both specified datasets are English. The implementation and model outputs will therefore target English. The report and demo labels can be written in French if the team prefers. The assignment submission and in-person defense are January 4, 2027.

### Deliverables

- Python source code for data preparation, training, inference, evaluation and the demo.
- Fixed dataset subsets and split manifests, with provenance and reproducibility metadata.
- Saved LSTM and T5 checkpoints, tokenizers, configurations and training logs.
- A test-set comparison table, learning curves, validation experiments and qualitative error analysis.
- A Gradio interface, setup instructions, model storage instructions and a final report.
- Optional Hugging Face Spaces deployment if resources permit. A working local demo is the required fallback.

## 2. Starting point and technical decisions

The repository currently contains a minimal uv project, `src/main.py` with a CUDA check, and a package entry point that prints a greeting. The README is empty. The project declares Python >=3.13 and PyTorch. Treat this as a scaffold.

1. Check the available CPU, GPU, GPU memory, disk and training time. Run the existing CUDA check in the intended environment.
2. Verify compatible versions of Python, PyTorch, Transformers and tokenizers on the actual machine. If Python 3.13 is unsupported by the selected packages, choose a supported version such as 3.12 and update `.python-version` and `pyproject.toml` together.
3. Keep uv and the lockfile. Add `datasets`, `transformers`, `scikit-learn`, `rouge-score`, `nltk`, `gradio`, `matplotlib`, `numpy`, `pytest`. Add `accelerate` if using the Hugging Face Trainer. Verify imports and a tiny training run before locking the environment.
4. Download public pretrained T5-small weights once, then fine-tune locally with PyTorch. No hosted inference API is needed. Record model and dataset revisions.
5. Start with CNN/DailyMail as the primary experiment. Run the same protocol on XSum as resources allow. If the deadline limits the second dataset, prioritize a complete three-model comparison on CNN/DailyMail and clearly label any partial XSum results.

## 3. Simplified repository layout

```text
src/textsummarizationnn/
  __init__.py
  main.py       # entry point, settings, training commands
  data.py       # loading, splitting and preprocessing
  models.py     # Lead-3, LSTM attention and T5
  evaluate.py   # shared scoring, plots and comparison
  app.py        # Gradio interface
tests/
  test_project.py
artifacts/
  splits/       # saved IDs and split metadata
  runs/         # logs, predictions and checkpoints
reports/        # figures and final report
README.md
```

Move the existing CUDA diagnostic into `main.py` and point the project script entry at `textsummarizationnn.main:main`. Keep settings in a Python dictionary in `main.py`, with optional command-line overrides. YAML is a human-readable configuration format that can store settings outside code. Separate YAML files and a parser are unnecessary for this small project, so this layout omits them. Exclude environments, caches, downloaded datasets and large checkpoints from Git.

## 4. Phase 1 — Data and baseline

### 4.1 Establish the data protocol

1. Load the manually downloaded CNN/DailyMail parquet shards locally from `data/`. Read all three train shards and the validation and test shards with Hugging Face Datasets' local parquet reader. CNN/DailyMail uses `article`, `highlights`, and `id`.
2. Normalize these into `id`, `source`, `reference`, `dataset`, `split`. Preserve original text and punctuation for evaluation. Remove empty sources or references and log counts.
3. Use all downloaded local parquet rows in their supplied partitions. The three train shards form training, the validation parquet forms validation, and the test parquet forms test. Do not sample or repartition. This preserves the official split protocol.
4. Keep the supplied train, validation and test partitions intact. Keep each ID, source and reference together in one record.
5. Save split IDs, local parquet filenames, row counts and length distributions. Assert split IDs do not overlap. Every model must load these same saved splits. For smoke tests, select small subsets at training time without changing the saved full manifests.
6. Inspect a handful of examples for reference style and length. XSum is typically one sentence and more abstractive, so report its results separately.

### 4.2 Exploratory analysis and preprocessing

1. Document each dataset's source URL, version, access procedure, license and usage conditions, approximate full size, language and selected subset size. Verify the dataset card and original terms before sharing any text.
2. Before training, fix the split and record the manifest. Explore training data for source and summary length distributions, missing values, duplicates, unusual characters and article-to-summary compression. Summarization has no class labels, so report relevant distributions and note this distinction.
3. Plot length distributions and inspect representative records. Discuss news-domain, language and geographic biases, duplicate leakage and potentially sensitive personal information. Anonymize sensitive personal data in any shared examples.
4. Explain each preprocessing decision. Preserve punctuation and case for T5, use sentence boundaries for Lead-3 and document the LSTM tokenizer and vocabulary. Fit vocabulary on training data only. Record truncation and cleaning counts.

### 4.3 Implement Lead-3

1. Use NLTK sentence tokenization and install its English `punkt_tab` data once.
2. Split each article into sentences and join the first three. Return all available sentences for articles with fewer than three.
3. Apply Lead-3 to the full original article and preserve punctuation and casing.
4. Generate validation and test predictions from the exact saved official partitions. Save JSONL records with shared ID, reference and Lead-3 prediction so later model outputs can be aligned for comparison.
5. Test empty input, short articles, punctuation, and selecting exactly three sentences.

**Exit criteria:** Validation and test predictions exist for the full saved splits and every output ID matches its source record.
 
## 5. Phase 2 — LSTM and T5

### 5.1 Build the LSTM with attention

1. Build a vocabulary using training sources and references only. Use a deterministic 30,000-record training subset sampled with the fixed seed from the full official training partition. Keep complete validation and test partitions. Start with a configurable 30,000-token cap and special PAD, UNK, BOS and EOS tokens. Save vocabulary and tokenization rules.
2. Implement a bidirectional LSTM encoder and an LSTM decoder. Use additive attention over encoder states with padding masks. Add coverage tracking and a weighted coverage-loss term to discourage reattending to the same source positions. Project the context and decoder state into vocabulary logits.
3. Use teacher forcing during training and shifted target tokens. Mask PAD positions in cross-entropy loss. Clip gradients and use Adam with configurable learning rate.
4. Start with embeddings and hidden size 256, dropout 0.3, batch size 128 and a configurable maximum source and target length, initially 400 source tokens and 64 target tokens. Match the source text window to the T5 comparison where practical and document tokenization differences.
5. Batch records, validate loss each epoch, save per-epoch training and validation loss, and stop after a configurable patience, initially three epochs without at least 0.001 validation-loss improvement. Compare generated ROUGE during Phase 6 evaluation. The project entry point plots both loss curves after training and displays a chosen validation article, generated summary, and reference.
6. Implement autoregressive decoding with EOS stopping and a maximum output length. Start with greedy decoding. Save the model, vocabulary, configuration and optimizer state for resuming training.
7. Test tensor shapes, attention normalization over non-padding tokens, finite loss, gradient flow and checkpoint reload. Overfit a tiny batch to verify the training loop.

### 5.2 Fine-tune T5-small

1. Load `t5-small` with its matching tokenizer and sequence-to-sequence model. Pin the model revision in the run metadata.
2. Prefix every source with `summarize: `. Tokenize inputs with truncation at 512 tokens including the prefix and special tokens. Record truncation rates.
3. Tokenize references separately. Mask label padding with -100 so it does not contribute to loss. Use dynamic padding per batch.
4. Start with learning rate 3e-4, effective batch size 16, 3 epochs and weight decay 0.01. Adjust microbatch size and gradient accumulation to fit memory. Use mixed precision only where supported and check for non-finite loss.
5. Evaluate and save at matching intervals. Select the best checkpoint on validation ROUGE-L with early stopping. Log training loss, validation loss and generated validation ROUGE.
6. Generate summaries with a fixed maximum output length and beam count. Start with four beams and tune on validation. Save tokenizer, model weights and generation settings together.
7. Run a small end-to-end smoke test, then verify that reloading the saved model reproduces a prediction under deterministic generation.

### 5.3 Make runs recoverable

For every run, record dataset manifest hash, seed, dependency versions, device, model settings, elapsed time and checkpoint path. Save checkpoints periodically and resume from the last complete checkpoint after interruption. Keep best and latest checkpoints separately when storage allows. Record peak GPU memory and examples per second to estimate remaining runtime.

**Exit criteria:** Both learned models train on the smoke subset, save and reload, and generate summaries for the same validation IDs.

## 6. Phase 3 — Evaluation and improvements

### 6.1 Shared evaluation

1. Use one shared evaluation function and the same fixed test IDs and references for Lead-3, LSTM and T5. Each model produces its own predictions on those identical articles. Store results together by ID with columns for Lead-3, LSTM and T5. Separate output files are optional for debugging. Verify identical ID sets before scoring.
2. Compute ROUGE-1, ROUGE-2 and ROUGE-L F1 with one pinned implementation and identical normalization. Document stemming and aggregation settings. Report scores on a consistent 0–100 scale.
3. Save per-example predictions, references and scores. Report aggregate scores per dataset and model, sample size, generation settings and inference time.
4. Plot and comment on training and validation loss and ROUGE by epoch for learned models. Generate summaries on a fixed training subset and the validation set using the same decoding settings to compute ROUGE. Label the training subset size. Discuss overfitting and early stopping. For Lead-3, mark training as not applicable.
5. Freeze model selection and decoding settings using validation only. Run the final test evaluation once after selection. Avoid tuning against test scores.

### 6.2 Controlled validation experiments

Run a small, documented search within the compute budget. Change one factor at a time from the chosen baseline where feasible.

| Factor | Initial candidates | Decision |
| --- | --- | --- |
| T5 learning rate | 1e-4, 3e-4 | Best validation ROUGE-L with stable loss |
| Maximum summary length | 48, 96, 128 tokens | Balance validation score and reference length |
| Beam count | 1, 4 | Compare quality and latency on the same validation set |
| Early stopping | Patience 2 or 3 evaluations | Check validation plateau and training cost |
| LSTM dropout | 0.2, 0.3 | Compare validation loss and ROUGE |

These are starting values. For XSum, consider shorter output limits based on training reference lengths. Beam experiments can reuse a checkpoint. Learning-rate and dropout experiments require retraining. Log all runs, including failed ones, and state which experiments were skipped.

### 6.3 Qualitative analysis

1. Select a reproducible sample of at least 30 test articles after settings are frozen, including short and long articles and cases where models disagree.
2. Read each source, reference and all three summaries. Annotate omissions, unsupported claims, repetitions, incoherence and truncation effects. Quote only short evidence spans as needed.
3. Keep an annotation sheet with IDs and brief rationale. If possible, have a second team member review ambiguous cases and record disagreements.
4. Report counts with the sample denominator and describe limitations. ROUGE measures overlap and can miss factual errors. Include representative successes and failures with source evidence.

**Exit criteria:** A single evaluation command produces comparable tables, plots and prediction files. The report explains the validation choices and qualitative findings.

## 7. Phase 4 — Demo and delivery

### 7.1 Inference and Gradio

1. Implement a reusable T5 inference function that loads the selected checkpoint and tokenizer once at startup, chooses an available device and uses inference mode.
2. Validate input by trimming whitespace and rejecting empty text. Tokenize with the same prefix and 512-token limit used in training. Notify the user when input was truncated.
3. Return the generated summary with clear errors for unavailable weights or generation failures. Keep model generation settings fixed to the selected validation configuration.
4. Build a Gradio interface with article input, summarize button, output, example articles and a truncation notice. Avoid logging submitted article content by default.
5. Test empty, short, long, unexpected Unicode and non-English input. Explain that the model is intended for English news. Test CPU fallback and repeated requests.
6. Run locally first. If deploying to Hugging Face Spaces, check resource limits and model licensing, store weights in an appropriate model repository, pin the revision and verify startup and a sample request. Document a single local launch command in the README, for example `uv run python -m textsummarizationnn.app`, with dependencies and checkpoint retrieval.

### 7.2 Documentation and final report

1. Write README instructions for environment setup, data preparation, training, evaluation and demo launch. Include hardware expectations, checkpoint retrieval and expected output locations.
2. Document dataset provenance, revisions, licenses, split sizes, seeds and known limitations. Provide a way to rebuild manifests or retrieve the saved ones.
3. Write the report with the problem, methods, shared protocol, results, learning curves, validation experiments, qualitative findings and limitations.
4. Back up checkpoints and record checksums or immutable revisions. Confirm a fresh environment can load the selected checkpoint and run inference.
5. Run tests and a clean smoke workflow. Review figures, tables and README commands against actual outputs.
6. Prepare a 15–20 page report excluding annexes. Include introduction and objectives, data and exploratory analysis, preprocessing, methodology, results and improvement experiments, error analysis and critical discussion, deployment architecture and limits, and conclusion. Include references, the shared Git repository link, team responsibilities and an AI-use declaration in the annexes.
7. Disclose which generative AI tools were used and for what tasks. Each team member must understand the code and choices. The team must perform the critical analysis and write the conclusions themselves.
8. Prepare a 10-minute in-person defense for January 4. Every member speaks. Rehearse the problem, data, methods, results, limits and live demo within the time limit.
9. Provide trained weights to the instructor through a documented accessible archive or model location with checksums and retrieval instructions. Verify access and inference from the saved weights.

## 8. Schedule to January 4, 2027

The dates below are a proposed allocation. Adjust after measuring training throughput.

| Dates | Work | Checkpoint |
| --- | --- | --- |
| Dec 19–21 | Environment, data protocol, manifests, Lead-3 | Reproducible baseline |
| Dec 22–26 | LSTM implementation and T5 fine-tuning | Both checkpoints reload |
| Dec 27–30 | Validation experiments, final evaluation, error review | Frozen results and figures |
| Dec 31–Jan 2 | Gradio, documentation, report | Working local demo |
| Jan 3–4 | Clean verification, backup and presentation | Submission package |

Assign one team member to data and evaluation, one to LSTM, and one to T5 and demo, with shared review of results. These are suggested responsibilities. Coordinate through shared configurations and prediction formats.

## 9. Risks and contingencies

| Risk | Response |
| --- | --- |
| Limited GPU or time | Benchmark early, reduce the training subset reproducibly, use gradient accumulation, and preserve shared evaluation IDs. Prioritize one complete dataset. |
| Long documents | Track truncation rate and disclose the 512-token T5 limit. Show a notice in the demo. Consider chunking only as a separately evaluated extension. |
| Hallucinations | Review source-supported claims manually, report error categories and avoid promising factual accuracy. |
| Overfitting | Monitor validation curves, use dropout and early stopping, and retain the best checkpoint. |
| Interrupted training | Save resumable checkpoints and run metadata. |
| Deployment limits | Deliver a tested local Gradio launch and document resource requirements. |

## 10. Suggested command interface

Implement and document commands equivalent to these examples. They are planned interfaces and will require the modules above.

```bash
uv sync
uv run textsummarizationnn prepare --dataset cnn_dailymail
uv run textsummarizationnn train --model lstm --dataset cnn_dailymail
uv run textsummarizationnn train --model t5 --dataset cnn_dailymail
uv run textsummarizationnn evaluate --split validation --dataset cnn_dailymail
uv run textsummarizationnn evaluate --split test --dataset cnn_dailymail
uv run textsummarizationnn serve --checkpoint artifacts/runs/t5-best
uv run pytest
```

## 11. Assignment compliance

| Requirement | Planned evidence |
| --- | --- |
| Python and PyTorch, trained or fine-tuned model | LSTM training and T5 fine-tuning scripts and saved weights |
| Documented data and exploratory analysis | Dataset cards, licenses, distributions, bias and preprocessing rationale |
| Fixed splits before experiments | Seeded scikit-learn split manifests shared by all models |
| Baseline, appropriate metrics and same test set | Lead-3 and shared ROUGE comparison |
| At least one justified improvement | Validation experiment table with selected setting and rationale |
| Learning curves and overfitting management | Training and validation loss and ROUGE curves, early stopping discussion |
| Critical analysis and ethics | Human-reviewed errors, limitations, bias, privacy and evaluation limitations |
| Reproducibility | Shared Git repository, uv lockfile, seeds, executable scripts and README |
| Functional demo | Gradio loads saved weights and handles empty, long and unexpected input |
| Report and defense | 15–20 pages excluding annexes, AI-use disclosure, team roles, references and 10-minute presentation with all members speaking |

Public hosting and Docker are optional enhancements. Request logging is optional and must respect privacy. Keep the local demo functional regardless of hosting.

## 12. Final acceptance checklist

- [ ] All three methods run on identical held-out test IDs.
- [ ] Dataset manifests, seeds, configurations and dependency lockfile are saved.
- [ ] Learned models reload from backed-up checkpoints.
- [ ] ROUGE-1, ROUGE-2 and ROUGE-L F1 are reported with sample counts.
- [ ] Training curves and validation experiments are documented.
- [ ] Qualitative review includes source-grounded error categories.
- [ ] Gradio handles empty and long inputs and generates a summary locally.
- [ ] README reproduces the workflow and the final report states limitations.

- [ ] Exploratory analysis, license verification, privacy and bias discussion are complete.
- [ ] Training and validation curves include loss and ROUGE, with overfitting commentary.
- [ ] Trained weights are provided and the documented single-command demo launches.
- [ ] Report meets the 15–20 page limit excluding annexes and includes the AI declaration and repository link.
- [ ] Team has written its own critical analysis and conclusions and rehearsed the 10-minute defense.
