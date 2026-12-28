"""Fine-tune, evaluate, sweep decoding, and run inference with T5-small.

Self-contained module importing only ``load_split`` from :mod:`textsummarizationnn.data`
so parallel LSTM work in ``models.py`` / ``main.py`` stays conflict-free.
"""

from __future__ import annotations

import argparse, hashlib, importlib.metadata, json, math, platform, random, time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from rouge_score import rouge_scorer
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    GenerationConfig,
    get_linear_schedule_with_warmup,
)

from .data import load_split

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

DEFAULT_MODEL_NAME = "t5-small"
T5_PREFIX = "summarize: "
ROUGE_METRICS = ("rouge1", "rouge2", "rougeL")
DEFAULT_SOURCE_MAX = 512
DEFAULT_TARGET_MAX = 96
DEFAULT_LABEL_MAX = 128
DEFAULT_NUM_BEAMS = 4
DEFAULT_LR = 3e-4
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_MICRO_BATCH_SIZE = 8
DEFAULT_GRAD_ACCUM = 2
DEFAULT_EPOCHS = 3
DEFAULT_PATIENCE = 3
DEFAULT_MIN_DELTA = 0.0
DEFAULT_WARMUP_RATIO = 0.05
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_SEED = 42
DEFAULT_ROUGE_STEMMER = True


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Check the Windows cu132 torch install and nvidia-smi.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {requested}")


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if precision not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError(f"Unsupported precision: {precision}")
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 requested but not supported on this GPU.")
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32


def _autocast(device: torch.device, amp_dtype: torch.dtype | None):
    if device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16):
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return torch.amp.autocast("cpu", enabled=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment_metadata(device: torch.device) -> dict[str, Any]:
    pkgs = ("torch", "transformers", "sentencepiece", "tokenizers", "rouge-score", "datasets", "numpy")
    versions = {}
    for name in pkgs:
        try:
            versions[name.replace("-", "_")] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name.replace("-", "_")] = None
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "torch_cuda": torch.version.cuda,
        **versions,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu_name"] = props.name
        info["gpu_total_memory_mb"] = round(props.total_memory / (1024 * 1024), 1)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def append_experiment_log(log_path: Path, entry: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def resolve_checkpoint_dir(path: str | Path) -> Path:
    candidate = Path(path)
    best = candidate / "best"
    if best.is_dir() and (best / "config.json").exists():
        return best
    if not (candidate / "config.json").exists():
        raise FileNotFoundError(f"No T5 checkpoint config.json found in {candidate}")
    return candidate


def select_subset(records: list[dict[str, Any]], count: int | None, seed: int) -> list[dict[str, Any]]:
    """Sample deterministically using the same RNG rule as ``models.py``."""
    if not count or count >= len(records):
        return list(records)
    return [records[i] for i in sorted(random.Random(seed).sample(range(len(records)), count))]


def prepare_source_text(text: str, prefix: str = T5_PREFIX) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text must not be empty.")
    return f"{prefix}{cleaned}"


def encode_with_truncation(text: str, tokenizer: Any, max_length: int) -> tuple[list[int], bool, int]:
    """Tokenize without silent truncation; returns ``(ids, was_truncated, orig_len)``."""
    if max_length < 2:
        raise ValueError("max_length must be at least 2 to hold content and EOS.")
    token_ids = list(tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
    orig_len = len(token_ids)
    if orig_len > max_length:
        eos_id = tokenizer.eos_token_id
        truncated_ids = token_ids[: max_length - 1] + [int(eos_id)] if eos_id is not None else token_ids[:max_length]
        return truncated_ids, True, orig_len
    return token_ids, False, orig_len


def _truncation_stats(flags: list[bool], lengths: list[int]) -> dict[str, Any]:
    total = len(flags)
    truncated = sum(flags)
    return {
        "count": total,
        "truncated": truncated,
        "truncation_rate": (truncated / total) if total else 0.0,
        "mean_tokens_before_truncation": (sum(lengths) / total) if total else 0.0,
        "max_tokens_before_truncation": max(lengths) if lengths else 0,
    }


class TokenizedSummarizationDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        source_max: int = DEFAULT_SOURCE_MAX,
        label_max: int = DEFAULT_LABEL_MAX,
        prefix: str = T5_PREFIX,
        include_labels: bool = True,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        src_flags, src_lens, tgt_flags, tgt_lens = [], [], [], []
        for row in records:
            input_ids, src_trunc, src_len = encode_with_truncation(
                prepare_source_text(row["source"], prefix), tokenizer, source_max
            )
            src_flags.append(src_trunc)
            src_lens.append(src_len)
            entry: dict[str, Any] = {
                "id": row["id"], "reference": row["reference"],
                "input_ids": input_ids, "attention_mask": [1] * len(input_ids),
            }
            if include_labels:
                label_ids, tgt_trunc, tgt_len = encode_with_truncation(
                    row["reference"].strip(), tokenizer, label_max
                )
                tgt_flags.append(tgt_trunc)
                tgt_lens.append(tgt_len)
                entry["labels"] = label_ids
            self.items.append(entry)
        self.truncation_stats = {
            "source": _truncation_stats(src_flags, src_lens),
            "target": _truncation_stats(tgt_flags, tgt_lens) if include_labels else None,
        }

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


class DynamicSeq2SeqCollator:
    """Pad each batch to its own max length; mask label padding with ``-100``."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_in = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_in), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_in), dtype=torch.long)
        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(item["attention_mask"], dtype=torch.long)
        out: dict[str, Any] = {
            "ids": [x["id"] for x in batch], "references": [x["reference"] for x in batch],
            "input_ids": input_ids, "attention_mask": attention_mask,
        }
        if "labels" in batch[0]:
            max_lbl = max(len(x["labels"]) for x in batch)
            labels = torch.full((len(batch), max_lbl), -100, dtype=torch.long)
            for i, item in enumerate(batch):
                labels[i, : len(item["labels"])] = torch.tensor(item["labels"], dtype=torch.long)
            out["labels"] = labels
        return out


def compute_rouge(
    predictions: list[str], references: list[str],
    use_stemmer: bool = DEFAULT_ROUGE_STEMMER, return_per_example: bool = False,
) -> dict[str, Any]:
    """Compute pinned ROUGE-1, ROUGE-2, and ROUGE-L F1 scores on a 0-100 scale."""
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same length.")
    if not predictions:
        empty: dict[str, Any] = {m: 0.0 for m in ROUGE_METRICS} | {"count": 0, "use_stemmer": use_stemmer}
        return empty | ({"per_example": []} if return_per_example else {})
    scorer = rouge_scorer.RougeScorer(list(ROUGE_METRICS), use_stemmer=use_stemmer)
    totals = {m: 0.0 for m in ROUGE_METRICS}
    per_example = []
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        row = {m: scores[m].fmeasure * 100.0 for m in ROUGE_METRICS}
        for m, v in row.items():
            totals[m] += v
        if return_per_example:
            per_example.append(row)
    result: dict[str, Any] = {m: totals[m] / len(predictions) for m in ROUGE_METRICS}
    result |= {"count": len(predictions), "use_stemmer": use_stemmer}
    if return_per_example:
        result["per_example"] = per_example
    return result


def _gen_settings(source_max: int, max_new_tokens: int, num_beams: int,
                  length_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
                  prefix: str = T5_PREFIX) -> dict[str, Any]:
    return {
        "prefix": prefix, "max_source_length": int(source_max),
        "max_new_tokens": int(max_new_tokens), "num_beams": int(num_beams),
        "do_sample": False, "length_penalty": float(length_penalty),
        "no_repeat_ngram_size": int(no_repeat_ngram_size),
    }


def _load_gen_settings(checkpoint_dir: Path) -> dict[str, Any]:
    path = checkpoint_dir / "generation_settings.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return _gen_settings(DEFAULT_SOURCE_MAX, DEFAULT_TARGET_MAX, DEFAULT_NUM_BEAMS)


def _gen_kwargs(tokenizer: Any, model: Any, settings: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(settings["max_new_tokens"]),
        "num_beams": int(settings["num_beams"]),
        "do_sample": False,
        "length_penalty": float(settings.get("length_penalty", 1.0)),
    }
    if int(settings.get("no_repeat_ngram_size", 0)) > 0:
        kwargs["no_repeat_ngram_size"] = int(settings["no_repeat_ngram_size"])
    for key in ("pad_token_id", "eos_token_id"):
        val = getattr(tokenizer, key, None)
        val = val if val is not None else getattr(model.config, key, None)
        if val is not None:
            kwargs[key] = int(val)
    return kwargs


def _save_hf_checkpoint(directory: Path, model: Any, tokenizer: Any, settings: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    write_json(directory / "generation_settings.json", settings)
    gen_cfg = GenerationConfig.from_model_config(model.config)
    gen_cfg.max_new_tokens = settings["max_new_tokens"]
    gen_cfg.max_length = None
    gen_cfg.num_beams = settings["num_beams"]
    gen_cfg.do_sample = False
    gen_cfg.length_penalty = settings["length_penalty"]
    gen_cfg.no_repeat_ngram_size = settings["no_repeat_ngram_size"]
    gen_cfg.save_pretrained(directory)


def _capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


@torch.inference_mode()
def evaluate_t5_dataset(
    model: Any, tokenizer: Any, dataset: TokenizedSummarizationDataset,
    device: torch.device, amp_dtype: torch.dtype | None, batch_size: int,
    gen_settings: dict[str, Any], compute_loss: bool = True, generate_text: bool = True,
    use_stemmer: bool = DEFAULT_ROUGE_STEMMER, desc: str = "Eval",
) -> dict[str, Any]:
    """Evaluate teacher-forced cross-entropy loss and/or deterministic ROUGE."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=DynamicSeq2SeqCollator(tokenizer.pad_token_id or 0))
    was_training = model.training
    model.eval()
    gen_kwargs = _gen_kwargs(tokenizer, model, gen_settings)
    total_loss, total_ex = 0.0, 0
    predictions, references, ids = [], [], []
    iterator: Any = tqdm(loader, total=len(loader), desc=desc, unit="batch", leave=False) if (tqdm and len(loader) > 1) else loader

    start = time.perf_counter()
    for batch in iterator:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        bsz = input_ids.shape[0]
        if compute_loss and "labels" in batch:
            with _autocast(device, amp_dtype):
                loss_val = float(model(input_ids=input_ids, attention_mask=attention_mask,
                                       labels=batch["labels"].to(device)).loss.item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"Non-finite validation loss: {loss_val}")
            total_loss += loss_val * bsz
        if generate_text:
            with _autocast(device, amp_dtype):
                generated = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
            predictions.extend(t.strip() for t in tokenizer.batch_decode(generated, skip_special_tokens=True))
            references.extend(batch["references"])
            ids.extend(batch["ids"])
        total_ex += bsz

    elapsed = time.perf_counter() - start
    if was_training:
        model.train()
    result: dict[str, Any] = {"count": total_ex, "elapsed_seconds": elapsed,
                              "examples_per_sec": (total_ex / elapsed) if elapsed > 0 else 0.0}
    if compute_loss:
        result["loss"] = (total_loss / total_ex) if total_ex else 0.0
    if generate_text:
        rouge = compute_rouge(predictions, references, use_stemmer=use_stemmer)
        result |= {"rouge1": rouge["rouge1"], "rouge2": rouge["rouge2"], "rougeL": rouge["rougeL"],
                   "ids": ids, "references": references, "predictions": predictions}
    return result


def plot_t5_history(history: list[dict[str, Any]], output_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    steps = [r["global_step"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(steps, [r["train_loss"] for r in history], marker="o", label="Train loss")
    if all(r.get("val_loss") is not None for r in history):
        axes[0].plot(steps, [r["val_loss"] for r in history], marker="o", label="Validation loss")
    axes[0].set(title="T5 cross-entropy loss", xlabel="Optimizer step", ylabel="Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for key, label in (("val_rouge1", "Val ROUGE-1"), ("val_rouge2", "Val ROUGE-2"), ("val_rougeL", "Val ROUGE-L")):
        if any(r.get(key) is not None for r in history):
            axes[1].plot(steps, [r.get(key) for r in history], marker="o", label=label)
    if any(r.get("train_rougeL") is not None for r in history):
        axes[1].plot(steps, [r.get("train_rougeL") for r in history], marker="s", linestyle="--", label="Train subset ROUGE-L")
    axes[1].set(title="T5 ROUGE F1 (0-100)", xlabel="Optimizer step", ylabel="F1 score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


@dataclass
class T5TrainConfig:
    dataset: str = "cnn_dailymail"
    model_name: str = DEFAULT_MODEL_NAME
    run_name: str = "baseline"
    epochs: int = DEFAULT_EPOCHS
    train_records: int | None = 30000
    val_records: int | None = 1000
    train_rouge_records: int = 128
    micro_batch_size: int = DEFAULT_MICRO_BATCH_SIZE
    grad_accum: int = DEFAULT_GRAD_ACCUM
    eval_batch_size: int = 16
    source_max: int = DEFAULT_SOURCE_MAX
    label_max: int = DEFAULT_LABEL_MAX
    max_new_tokens: int = DEFAULT_TARGET_MAX
    num_beams: int = DEFAULT_NUM_BEAMS
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    lr: float = DEFAULT_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    warmup_ratio: float = DEFAULT_WARMUP_RATIO
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    patience: int = DEFAULT_PATIENCE
    min_delta: float = DEFAULT_MIN_DELTA
    eval_every_steps: int = 0
    seed: int = DEFAULT_SEED
    device_name: str = "auto"
    precision: str = "auto"
    prefix: str = T5_PREFIX
    use_stemmer: bool = DEFAULT_ROUGE_STEMMER


def train_t5(config: T5TrainConfig, root: Path = Path("."), resume: bool = False) -> dict[str, Any]:
    """Fine-tune T5-small with native PyTorch, dynamic padding, and resume support."""
    run_dir = root / "artifacts" / "runs" / config.dataset / "t5" / config.run_name
    best_dir, latest_dir = run_dir / "best", run_dir / "latest"
    exp_log = root / "reports" / "t5" / "experiments.jsonl"
    run_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(config.device_name)
    amp_dtype = resolve_amp_dtype(config.precision, device)
    seed_everything(config.seed)
    manifest_path = root / "artifacts" / "splits" / f"{config.dataset}.json"
    manifest_sha = sha256_file(manifest_path) if manifest_path.exists() else "missing"
    gen_settings = _gen_settings(config.source_max, config.max_new_tokens, config.num_beams,
                                 config.length_penalty, config.no_repeat_ngram_size, config.prefix)
    started_at, wall_start = _utc_now(), time.perf_counter()

    try:
        full_train = load_split(config.dataset, "train", root)
        full_val = load_split(config.dataset, "validation", root)
        train_rows = select_subset(full_train, config.train_records, config.seed)
        val_rows = select_subset(full_val, config.val_records, config.seed)
        tr_rouge_rows = select_subset(train_rows, config.train_rouge_records, config.seed) if config.train_rouge_records > 0 else []

        write_json(run_dir / "training_subset.json", {"seed": config.seed, "selected_count": len(train_rows),
                   "source_split_count": len(full_train), "ids": [r["id"] for r in train_rows]})
        write_json(run_dir / "validation_subset.json", {"seed": config.seed, "selected_count": len(val_rows),
                   "source_split_count": len(full_val), "ids": [r["id"] for r in val_rows]})

        if resume and not (latest_dir / "trainer_state.pt").exists():
            raise FileNotFoundError(f"Cannot resume: no trainer_state.pt in {latest_dir}")
        load_src = str(latest_dir) if resume else config.model_name
        tokenizer = AutoTokenizer.from_pretrained(load_src)
        model = AutoModelForSeq2SeqLM.from_pretrained(load_src).to(device)
        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must define a pad_token_id for dynamic padding.")
        model_revision = str(getattr(model.config, "_commit_hash", None) or ("local" if Path(config.model_name).exists() else "unknown"))

        train_ds = TokenizedSummarizationDataset(train_rows, tokenizer, config.source_max, config.label_max, config.prefix)
        val_ds = TokenizedSummarizationDataset(val_rows, tokenizer, config.source_max, config.label_max, config.prefix)
        tr_rouge_ds = TokenizedSummarizationDataset(tr_rouge_rows, tokenizer, config.source_max, config.label_max, config.prefix) if tr_rouge_rows else None

        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        steps_per_ep = math.ceil(math.ceil(len(train_ds) / config.micro_batch_size) / config.grad_accum)
        total_steps = max(steps_per_ep * config.epochs, 1)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * config.warmup_ratio), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=True) if (device.type == "cuda" and amp_dtype == torch.float16) else None

        start_ep, start_step_ep, global_step, eval_idx = 1, 0, 0, 0
        best_rl, best_step, stale = -1.0, 0, 0
        history: list[dict[str, Any]] = []
        train_secs, train_ex = 0.0, 0

        if resume:
            saved = torch.load(latest_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            if scaler is not None and saved.get("scaler") is not None:
                scaler.load_state_dict(saved["scaler"])
            start_ep, start_step_ep = int(saved["next_epoch"]), int(saved.get("next_step_in_epoch", 0))
            global_step, eval_idx = int(saved["global_step"]), int(saved["eval_count"])
            best_rl, best_step, stale = float(saved["best_rouge_l"]), int(saved.get("best_step", 0)), int(saved["stale"])
            history = list(saved["history"])
            train_secs, train_ex = float(saved.get("total_train_seconds", 0.0)), int(saved.get("total_train_examples", 0))
            if "rng_state" in saved:
                _restore_rng(saved["rng_state"])

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        write_json(run_dir / "config.json", asdict(config))
        collator = DynamicSeq2SeqCollator(tokenizer.pad_token_id)

        def eval_and_save(epoch: int, step_ep: int, tr_loss: float, next_ep: int, next_step_ep: int) -> bool:
            nonlocal eval_idx, best_rl, best_step, stale
            val_m = evaluate_t5_dataset(model, tokenizer, val_ds, device, amp_dtype, config.eval_batch_size,
                                        gen_settings, True, True, config.use_stemmer, f"Val ep{epoch} step{global_step}")
            tr_m = (evaluate_t5_dataset(model, tokenizer, tr_rouge_ds, device, amp_dtype, config.eval_batch_size,
                                        gen_settings, False, True, config.use_stemmer, f"TrainROUGE ep{epoch}")
                    if tr_rouge_ds is not None else None)
            eval_idx += 1
            history.append({
                "eval_index": eval_idx, "epoch": epoch, "step_in_epoch": step_ep, "global_step": global_step,
                "train_loss": tr_loss, "val_loss": val_m["loss"],
                "val_rouge1": val_m["rouge1"], "val_rouge2": val_m["rouge2"], "val_rougeL": val_m["rougeL"],
                "val_eval_seconds": val_m["elapsed_seconds"],
                "train_rouge_count": len(tr_rouge_ds) if tr_rouge_ds else 0,
                "train_rouge1": tr_m["rouge1"] if tr_m else None,
                "train_rouge2": tr_m["rouge2"] if tr_m else None,
                "train_rougeL": tr_m["rougeL"] if tr_m else None,
                "lr": scheduler.get_last_lr()[0],
            })
            write_json(run_dir / "history.json", history)
            plot_t5_history(history, run_dir / "learning_curves.png")

            if val_m["rougeL"] > best_rl + config.min_delta:
                best_rl, best_step, stale = val_m["rougeL"], global_step, 0
                _save_hf_checkpoint(best_dir, model, tokenizer, gen_settings)
            else:
                stale += 1

            _save_hf_checkpoint(latest_dir, model, tokenizer, gen_settings)
            torch.save({
                "next_epoch": next_ep, "next_step_in_epoch": next_step_ep, "global_step": global_step,
                "eval_count": eval_idx, "best_rouge_l": best_rl, "best_step": best_step, "stale": stale,
                "history": history, "total_train_seconds": train_secs, "total_train_examples": train_ex,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler else None, "rng_state": _capture_rng(),
            }, latest_dir / "trainer_state.pt")

            tr_note = f" train_rougeL={tr_m['rougeL']:.2f}" if tr_m else ""
            print(f"[eval {eval_idx}] ep={epoch}/{config.epochs} step={global_step}/{total_steps} "
                  f"train_loss={tr_loss:.4f} val_loss={val_m['loss']:.4f} "
                  f"R1={val_m['rouge1']:.2f} R2={val_m['rouge2']:.2f} RL={val_m['rougeL']:.2f}"
                  f"{tr_note} stale={stale}/{config.patience}")
            return stale >= config.patience

        stopped_early = False
        for epoch in range(start_ep, config.epochs + 1):
            if stopped_early:
                break
            loader = DataLoader(train_ds, batch_size=config.micro_batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(config.seed + epoch), collate_fn=collator)
            batches = list(loader)
            skip = (start_step_ep * config.grad_accum) if epoch == start_ep else 0
            start_step_ep = 0
            model.train()
            run_loss, run_ex, step_ep, did_eval = 0.0, 0, skip // config.grad_accum, False
            groups = range(skip, len(batches), config.grad_accum)
            it: Any = tqdm(groups, total=math.ceil(max(len(batches) - skip, 0) / config.grad_accum),
                           desc=f"Epoch {epoch}/{config.epochs} train", unit="step", leave=False) if tqdm else groups

            for g_start in it:
                group = batches[g_start : g_start + config.grad_accum]
                optimizer.zero_grad(set_to_none=True)
                t0, g_ex, g_loss = time.perf_counter(), 0, 0.0
                for batch in group:
                    inp, mask, lbl = batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device)
                    with _autocast(device, amp_dtype):
                        loss = model(input_ids=inp, attention_mask=mask, labels=lbl).loss
                    loss_val = float(loss.item())
                    if not math.isfinite(loss_val):
                        raise FloatingPointError(f"Non-finite training loss at ep={epoch} step={global_step + 1}: {loss_val}")
                    scaled = loss / len(group)
                    (scaler.scale(scaled) if scaler else scaled).backward()
                    g_loss += loss_val * inp.shape[0]
                    g_ex += inp.shape[0]

                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    optimizer.step()
                scheduler.step()

                train_secs += time.perf_counter() - t0
                train_ex += g_ex
                run_loss, run_ex = run_loss + g_loss, run_ex + g_ex
                global_step += 1
                step_ep += 1
                did_eval = False

                if config.eval_every_steps > 0 and global_step % config.eval_every_steps == 0:
                    is_end = (g_start + config.grad_accum) >= len(batches)
                    stopped_early = eval_and_save(epoch, step_ep, run_loss / max(run_ex, 1),
                                                  epoch + 1 if is_end else epoch, 0 if is_end else step_ep)
                    did_eval, run_loss, run_ex = True, 0.0, 0
                    if stopped_early:
                        break

            if not stopped_early and not did_eval and run_ex > 0:
                stopped_early = eval_and_save(epoch, step_ep, run_loss / max(run_ex, 1), epoch + 1, 0)

        if not (best_dir / "config.json").exists():
            raise RuntimeError("Training ended without producing a best checkpoint.")

        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None
        best_rec = max(history, key=lambda r: r["val_rougeL"]) if history else None
        metadata = {
            "status": "completed", "run_name": config.run_name, "dataset": config.dataset,
            "model_name": config.model_name, "model_revision": model_revision,
            "manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
            "started_at": started_at, "finished_at": _utc_now(),
            "elapsed_seconds": round(time.perf_counter() - wall_start, 2),
            "train_elapsed_seconds": round(train_secs, 2),
            "examples_per_sec": round(train_ex / train_secs, 2) if train_secs > 0 else 0.0,
            "peak_gpu_memory_mb": peak_mb, "precision": str(amp_dtype) if amp_dtype else "fp32",
            "config": asdict(config), "effective_batch_size": config.micro_batch_size * config.grad_accum,
            "generation_settings": gen_settings,
            "rouge_settings": {"metrics": list(ROUGE_METRICS), "use_stemmer": config.use_stemmer, "scale": "0-100"},
            "train_truncation": train_ds.truncation_stats, "validation_truncation": val_ds.truncation_stats,
            "best_checkpoint": str(best_dir), "latest_checkpoint": str(latest_dir),
            "best_step": best_step, "best_val_rougeL": best_rl, "best_metrics": best_rec,
            "stopped_early": stopped_early, "environment": collect_environment_metadata(device),
        }
        write_json(run_dir / "metadata.json", metadata)
        append_experiment_log(exp_log, {
            "timestamp": metadata["finished_at"], "type": "train", "status": "completed",
            "dataset": config.dataset, "run_name": config.run_name, "model_name": config.model_name,
            "model_revision": model_revision, "train_count": len(train_rows), "val_count": len(val_rows),
            "lr": config.lr, "effective_batch_size": metadata["effective_batch_size"],
            "epochs": config.epochs, "patience": config.patience,
            "max_new_tokens": config.max_new_tokens, "num_beams": config.num_beams,
            "best_step": best_step, "best_val_rougeL": best_rl,
            "best_val_rouge1": best_rec["val_rouge1"] if best_rec else None,
            "best_val_rouge2": best_rec["val_rouge2"] if best_rec else None,
            "best_val_loss": best_rec["val_loss"] if best_rec else None,
            "train_source_trunc_rate": train_ds.truncation_stats["source"]["truncation_rate"],
            "examples_per_sec": metadata["examples_per_sec"], "peak_gpu_memory_mb": peak_mb,
            "elapsed_seconds": metadata["elapsed_seconds"], "checkpoint": str(best_dir),
        })
        return metadata
    except Exception as error:
        append_experiment_log(exp_log, {
            "timestamp": _utc_now(), "type": "train", "status": "failed",
            "dataset": config.dataset, "run_name": config.run_name, "model_name": config.model_name,
            "lr": config.lr, "max_new_tokens": config.max_new_tokens, "num_beams": config.num_beams,
            "error": f"{type(error).__name__}: {error}",
        })
        raise


def predict_t5(
    dataset: str, split: str, checkpoint: str | Path, root: Path = Path("."),
    batch_size: int = 16, max_records: int | None = None, seed: int = DEFAULT_SEED,
    device_name: str = "auto", precision: str = "auto", max_new_tokens: int | None = None,
    num_beams: int | None = None, length_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None, source_max: int | None = None,
    use_stemmer: bool = DEFAULT_ROUGE_STEMMER, output_path: Path | None = None,
) -> dict[str, Any]:
    """Generate aligned JSONL predictions from a saved T5 checkpoint."""
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'.")
    ckpt_dir = resolve_checkpoint_dir(checkpoint)
    device = select_device(device_name)
    amp_dtype = resolve_amp_dtype(precision, device)
    gen_settings = _load_gen_settings(ckpt_dir)
    for k, v in (("max_source_length", source_max), ("max_new_tokens", max_new_tokens),
                 ("num_beams", num_beams), ("length_penalty", length_penalty),
                 ("no_repeat_ngram_size", no_repeat_ngram_size)):
        if v is not None:
            gen_settings[k] = float(v) if k == "length_penalty" else int(v)

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(ckpt_dir).to(device).eval()
    full_rows = load_split(dataset, split, root)
    rows = select_subset(full_rows, max_records, seed)
    is_partial = len(rows) != len(full_rows)
    ds = TokenizedSummarizationDataset(rows, tokenizer, int(gen_settings["max_source_length"]),
                                       prefix=str(gen_settings.get("prefix", T5_PREFIX)), include_labels=False)
    m = evaluate_t5_dataset(model, tokenizer, ds, device, amp_dtype, batch_size, gen_settings,
                            False, True, use_stemmer, f"Predict {split}")

    if output_path is not None:
        target = Path(output_path)
    elif is_partial:
        tag = f"n{len(rows)}_b{gen_settings['num_beams']}_m{gen_settings['max_new_tokens']}"
        target = root / "artifacts" / "runs" / dataset / "t5_partial" / f"{split}_{tag}.jsonl"
    else:
        target = root / "artifacts" / "runs" / dataset / f"{split}_t5.jsonl"

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row_id, ref, pred in zip(m["ids"], m["references"], m["predictions"]):
            stream.write(json.dumps({"id": row_id, "reference": ref, "t5": pred}, ensure_ascii=False) + "\n")

    summary = {
        "dataset": dataset, "split": split, "is_partial": is_partial,
        "count": m["count"], "split_count": len(full_rows),
        "checkpoint": str(ckpt_dir), "output": str(target), "generation_settings": gen_settings,
        "rouge_settings": {"metrics": list(ROUGE_METRICS), "use_stemmer": use_stemmer, "scale": "0-100"},
        "rouge1": m["rouge1"], "rouge2": m["rouge2"], "rougeL": m["rougeL"],
        "source_truncation": ds.truncation_stats["source"],
        "elapsed_seconds": round(m["elapsed_seconds"], 2),
        "ms_per_example": round((m["elapsed_seconds"] / max(m["count"], 1)) * 1000.0, 2),
        "examples_per_sec": round(m["examples_per_sec"], 2),
        "device": str(device), "precision": str(amp_dtype) if amp_dtype else "fp32",
    }
    write_json(target.with_suffix(".metrics.json"), summary)
    return summary


def sweep_decoding(
    dataset: str, checkpoint: str | Path, max_new_tokens_list: list[int], num_beams_list: list[int],
    root: Path = Path("."), split: str = "validation", val_records: int | None = 1000,
    batch_size: int = 16, seed: int = DEFAULT_SEED, device_name: str = "auto",
    precision: str = "auto", length_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
    use_stemmer: bool = DEFAULT_ROUGE_STEMMER, label: str = "default",
) -> list[dict[str, Any]]:
    """Sweep decoding settings on validation while reusing one loaded checkpoint."""
    if split != "validation":
        raise ValueError("Decoding sweeps must run on validation only to avoid test leakage.")
    ckpt_dir = resolve_checkpoint_dir(checkpoint)
    device = select_device(device_name)
    amp_dtype = resolve_amp_dtype(precision, device)
    base = _load_gen_settings(ckpt_dir)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(ckpt_dir).to(device).eval()
    rows = select_subset(load_split(dataset, "validation", root), val_records, seed)
    ds = TokenizedSummarizationDataset(rows, tokenizer, int(base["max_source_length"]),
                                       prefix=str(base.get("prefix", T5_PREFIX)), include_labels=False)

    results, exp_log = [], root / "reports" / "t5" / "experiments.jsonl"
    for max_new in max_new_tokens_list:
        for beams in num_beams_list:
            settings = {**base, "max_new_tokens": int(max_new), "num_beams": int(beams),
                        "do_sample": False, "length_penalty": float(length_penalty),
                        "no_repeat_ngram_size": int(no_repeat_ngram_size)}
            m = evaluate_t5_dataset(model, tokenizer, ds, device, amp_dtype, batch_size, settings,
                                    False, True, use_stemmer, f"Sweep m={max_new} b={beams}")
            row = {
                "timestamp": _utc_now(), "type": "decoding_sweep", "status": "completed",
                "label": label, "dataset": dataset, "checkpoint": str(ckpt_dir),
                "val_count": len(rows), "max_new_tokens": int(max_new), "num_beams": int(beams),
                "length_penalty": float(length_penalty), "no_repeat_ngram_size": int(no_repeat_ngram_size),
                "rouge1": m["rouge1"], "rouge2": m["rouge2"], "rougeL": m["rougeL"],
                "elapsed_seconds": round(m["elapsed_seconds"], 2),
                "ms_per_example": round((m["elapsed_seconds"] / max(m["count"], 1)) * 1000.0, 2),
            }
            results.append(row)
            append_experiment_log(exp_log, row)
            print(f"[sweep] m={max_new} b={beams} R1={row['rouge1']:.2f} R2={row['rouge2']:.2f} "
                  f"RL={row['rougeL']:.2f} ({row['ms_per_example']:.1f} ms/ex)")
    write_json(root / "reports" / "t5" / f"decoding_sweep_{label}.json", results)
    return results


class T5Summarizer:
    """Reusable single-article T5 inference wrapper (ready for the Gradio demo)."""

    def __init__(self, checkpoint: str | Path, device_name: str = "auto", precision: str = "auto") -> None:
        self.checkpoint_dir = resolve_checkpoint_dir(checkpoint)
        self.device = select_device(device_name)
        self.amp_dtype = resolve_amp_dtype(precision, self.device)
        self.gen_settings = _load_gen_settings(self.checkpoint_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.checkpoint_dir).to(self.device).eval()
        self.gen_kwargs = _gen_kwargs(self.tokenizer, self.model, self.gen_settings)

    @torch.inference_mode()
    def summarize(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must not be empty.")
        max_src = int(self.gen_settings.get("max_source_length", DEFAULT_SOURCE_MAX))
        ids, truncated, orig_len = encode_with_truncation(
            prepare_source_text(text, str(self.gen_settings.get("prefix", T5_PREFIX))), self.tokenizer, max_src
        )
        t_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()
        with _autocast(self.device, self.amp_dtype):
            gen = self.model.generate(input_ids=t_ids, attention_mask=torch.ones_like(t_ids), **self.gen_kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "summary": self.tokenizer.decode(gen[0], skip_special_tokens=True).strip(),
            "truncated": truncated, "input_tokens": len(ids), "original_input_tokens": orig_len,
            "max_source_length": max_src, "latency_ms": latency_ms,
        }


def summarize_t5(text: str, checkpoint: str | Path, device_name: str = "auto", precision: str = "auto") -> dict[str, Any]:
    return T5Summarizer(checkpoint, device_name=device_name, precision=precision).summarize(text)


def _add_runtime_args(parser: argparse.ArgumentParser, with_dataset: bool = True) -> None:
    if with_dataset:
        parser.add_argument("--dataset", default="cnn_dailymail")
        parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="Fine-tune or resume T5-small.")
    _add_runtime_args(tr)
    tr.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    tr.add_argument("--run-name", default="baseline")
    tr.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    tr.add_argument("--train-records", type=int, default=30000, help="0 for full split.")
    tr.add_argument("--val-records", type=int, default=1000, help="0 for full split.")
    tr.add_argument("--train-rouge-records", type=int, default=128, help="0 to skip.")
    tr.add_argument("--micro-batch-size", type=int, default=DEFAULT_MICRO_BATCH_SIZE)
    tr.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    tr.add_argument("--eval-batch-size", type=int, default=16)
    tr.add_argument("--source-max", type=int, default=DEFAULT_SOURCE_MAX)
    tr.add_argument("--label-max", type=int, default=DEFAULT_LABEL_MAX)
    tr.add_argument("--max-new-tokens", type=int, default=DEFAULT_TARGET_MAX)
    tr.add_argument("--num-beams", type=int, default=DEFAULT_NUM_BEAMS)
    tr.add_argument("--length-penalty", type=float, default=1.0)
    tr.add_argument("--no-repeat-ngram-size", type=int, default=0)
    tr.add_argument("--lr", type=float, default=DEFAULT_LR)
    tr.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    tr.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    tr.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    tr.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    tr.add_argument("--min-delta", type=float, default=DEFAULT_MIN_DELTA)
    tr.add_argument("--eval-every-steps", type=int, default=0)
    tr.add_argument("--resume", action="store_true")

    pr = sub.add_parser("predict", help="Generate aligned validation/test JSONL predictions.")
    _add_runtime_args(pr)
    pr.add_argument("--split", choices=("validation", "test"), required=True)
    pr.add_argument("--checkpoint", required=True)
    pr.add_argument("--batch-size", type=int, default=16)
    pr.add_argument("--max-records", type=int, default=0, help="0 for full split.")
    pr.add_argument("--max-new-tokens", type=int, default=None)
    pr.add_argument("--num-beams", type=int, default=None)
    pr.add_argument("--length-penalty", type=float, default=None)
    pr.add_argument("--no-repeat-ngram-size", type=int, default=None)
    pr.add_argument("--source-max", type=int, default=None)
    pr.add_argument("--output", default=None)

    sw = sub.add_parser("sweep", help="Sweep max_new_tokens and num_beams on validation.")
    _add_runtime_args(sw)
    sw.add_argument("--checkpoint", required=True)
    sw.add_argument("--max-new-tokens", type=int, nargs="+", default=[48, 96, 128])
    sw.add_argument("--num-beams", type=int, nargs="+", default=[1, 4])
    sw.add_argument("--val-records", type=int, default=1000, help="0 for full validation.")
    sw.add_argument("--batch-size", type=int, default=16)
    sw.add_argument("--length-penalty", type=float, default=1.0)
    sw.add_argument("--no-repeat-ngram-size", type=int, default=0)
    sw.add_argument("--label", default="baseline")

    sm = sub.add_parser("summarize", help="Summarize one article string from a checkpoint.")
    _add_runtime_args(sm, with_dataset=False)
    sm.add_argument("--checkpoint", required=True)
    sm.add_argument("--text", required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "train":
        cfg = T5TrainConfig(
            dataset=args.dataset, model_name=args.model_name, run_name=args.run_name, epochs=args.epochs,
            train_records=args.train_records or None, val_records=args.val_records or None,
            train_rouge_records=args.train_rouge_records, micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum, eval_batch_size=args.eval_batch_size,
            source_max=args.source_max, label_max=args.label_max, max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams, length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size, lr=args.lr, weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio, max_grad_norm=args.max_grad_norm, patience=args.patience,
            min_delta=args.min_delta, eval_every_steps=args.eval_every_steps, seed=args.seed,
            device_name=args.device, precision=args.precision,
        )
        out: Any = train_t5(cfg, resume=args.resume)
    elif args.command == "predict":
        out = predict_t5(
            args.dataset, args.split, args.checkpoint, batch_size=args.batch_size,
            max_records=args.max_records or None, seed=args.seed, device_name=args.device,
            precision=args.precision, max_new_tokens=args.max_new_tokens, num_beams=args.num_beams,
            length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size,
            source_max=args.source_max, output_path=Path(args.output) if args.output else None,
        )
    elif args.command == "sweep":
        out = sweep_decoding(
            args.dataset, args.checkpoint, args.max_new_tokens, args.num_beams,
            val_records=args.val_records or None, batch_size=args.batch_size, seed=args.seed,
            device_name=args.device, precision=args.precision, length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size, label=args.label,
        )
    else:
        out = summarize_t5(args.text, args.checkpoint, device_name=args.device, precision=args.precision)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
