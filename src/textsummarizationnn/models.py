"""Lead-3 baseline and LSTM with additive attention."""

import argparse
import json
import re
import os
import random
import shutil
from collections import Counter
from pathlib import Path

# Keep Triton's current fusion behavior explicit and avoid its default-change warning.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from .data import load_split

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS]


def select_device(requested="cuda"):
    """Select an explicit device and fail instead of silently using CPU."""
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but PyTorch cannot access a CUDA GPU. "
                "Check WSL with nvidia-smi and verify torch.version.cuda."
            )
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {requested}")


def lead3(text):
    """Return the first three NLTK-tokenized sentences, or all available."""
    if not isinstance(text, str) or not text.strip():
        return ""
    try:
        from nltk import sent_tokenize
        sentences = sent_tokenize(text)
    except LookupError as error:
        raise RuntimeError("NLTK sentence data is missing. Run: uv run python -c \"import nltk; nltk.download('punkt_tab')\"") from error
    return " ".join(sentences[:3])


def predict_split(dataset, split, root=Path(".")):
    records = load_split(dataset, split, root)
    output = root / "artifacts" / "runs" / dataset / f"{split}_lead3.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps({"id": row["id"], "reference": row["reference"],
                                     "lead3": lead3(row["source"])}, ensure_ascii=False) + "\n")
    return output, len(records)


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


def make_vocab(records, max_vocab=30000):
    counts = Counter(token for row in records
                     for text in (row["source"], row["reference"])
                     for token in tokenize(text))
    words = [word for word, _ in counts.most_common(max_vocab - len(SPECIALS))
             if word not in SPECIALS]
    return {word: i for i, word in enumerate(SPECIALS + words)}


def encode(text, vocab, maximum, target=False):
    tokens = tokenize(text)[:maximum - (2 if target else 0)]
    ids = [vocab.get(t, 1) for t in tokens]
    return ([2] + ids + [3]) if target else ids


class AttentionLSTM(nn.Module):
    def __init__(self, vocab_size, embedding=256, hidden=256, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=0)
        self.encoder = nn.LSTM(embedding, hidden, batch_first=True, bidirectional=True)
        self.init_h = nn.Linear(hidden * 2, hidden)
        self.init_c = nn.Linear(hidden * 2, hidden)
        self.attn = nn.Linear(hidden * 3, hidden)
        self.attn_score = nn.Linear(hidden, 1, bias=False)
        self.decoder = nn.LSTMCell(embedding + hidden * 2, hidden)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden * 3, vocab_size)
        self.hidden = hidden

    def encode(self, source, lengths):
        embedded = self.dropout(self.embedding(source))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, (h, c) = self.encoder(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=source.shape[1])
        hcat, ccat = torch.cat((h[-2], h[-1]), 1), torch.cat((c[-2], c[-1]), 1)
        state = (torch.tanh(self.init_h(hcat)), torch.tanh(self.init_c(ccat)))
        mask = torch.arange(source.shape[1], device=source.device)[None, :] < lengths[:, None]
        return encoded, state, mask

    def step(self, token, state, encoded, mask):
        h, c = state
        query = h[:, None, :].expand(-1, encoded.shape[1], -1)
        energies = self.attn_score(torch.tanh(self.attn(torch.cat((encoded, query), -1)))).squeeze(-1)
        weights = energies.masked_fill(~mask, -1e9).softmax(-1)
        context = torch.bmm(weights[:, None, :], encoded).squeeze(1)
        h, c = self.decoder(torch.cat((self.embedding(token), context), -1), (h, c))
        logits = self.output(self.dropout(torch.cat((h, context), -1)))
        return logits, (h, c), weights, context

    def forward(self, source, lengths, target):
        encoded, state, mask = self.encode(source, lengths)
        logits = []
        coverage = encoded.new_zeros(mask.shape, dtype=encoded.dtype)
        coverage_sum = encoded.new_zeros(())
        valid_steps = encoded.new_zeros(())
        token = target[:, 0]
        for step in range(1, target.shape[1]):
            pred, state, attention, _ = self.step(token, state, encoded, mask)
            logits.append(pred)
            valid = target[:, step].ne(0)
            overlap = torch.minimum(attention, coverage).sum(dim=1)
            coverage_sum = coverage_sum + (overlap * valid).sum()
            valid_steps = valid_steps + valid.sum()
            coverage = coverage + attention * valid[:, None]
            token = target[:, step]
        return torch.stack(logits, dim=1), coverage_sum / valid_steps.clamp_min(1)

    @torch.inference_mode()
    def generate(self, source, lengths, max_length=64):
        encoded, state, mask = self.encode(source, lengths)
        token = torch.full((source.shape[0],), 2, dtype=torch.long, device=source.device)
        result = []
        finished = torch.zeros_like(token, dtype=torch.bool)
        for _ in range(max_length):
            logits, state, _, _ = self.step(token, state, encoded, mask)
            logits[:, :3] = -torch.inf
            token = logits.argmax(-1)
            result.append(token)
            finished |= token.eq(3)
            if finished.all():
                break
        return torch.stack(result, 1)


class PointerGeneratorLSTM(AttentionLSTM):
    """Attention LSTM with a per-step generate/copy probability."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.p_gen = nn.Linear(self.hidden * 3 + self.embedding.embedding_dim, 1)

    def pointer_step(self, token, state, encoded, mask, source_extended, output_size):
        logits, state, attention, context = self.step(token, state, encoded, mask)
        generation = logits.softmax(-1)
        h, _ = state
        embedded = self.embedding(token)
        p_generate = torch.sigmoid(self.p_gen(torch.cat((context, h, embedded), -1)))
        distribution = torch.zeros((token.shape[0], output_size), device=token.device)
        distribution[:, :generation.shape[1]] = p_generate * generation
        distribution.scatter_add_(1, source_extended, (1 - p_generate) * attention)
        return distribution, state, attention

    def forward(self, source, source_extended, lengths, target, output_size):
        encoded, state, mask = self.encode(source, lengths)
        distributions, coverage = [], encoded.new_zeros(mask.shape)
        overlap_total, valid_total = encoded.new_zeros(()), encoded.new_zeros(())
        token = target[:, 0]
        for step in range(1, target.shape[1]):
            distribution, state, attention = self.pointer_step(
                token, state, encoded, mask, source_extended, output_size)
            distributions.append(distribution)
            valid = target[:, step].ne(0)
            overlap_total += (torch.minimum(attention, coverage).sum(1) * valid).sum()
            valid_total += valid.sum()
            coverage = coverage + attention * valid[:, None]
            token = target[:, step]
            token = torch.where(token < self.embedding.num_embeddings, token, torch.ones_like(token))
        return torch.stack(distributions, 1), overlap_total / valid_total.clamp_min(1)

    @torch.inference_mode()
    def generate_pointer(self, source, source_extended, lengths, max_length, output_size):
        encoded, state, mask = self.encode(source, lengths)
        token = torch.full((source.shape[0],), 2, dtype=torch.long, device=source.device)
        result, finished = [], torch.zeros_like(token, dtype=torch.bool)
        for _ in range(max_length):
            distribution, state, _ = self.pointer_step(
                token, state, encoded, mask, source_extended, output_size)
            distribution[:, :3] = 0
            token = distribution.argmax(-1)
            result.append(token)
            finished |= token.eq(3)
            if finished.all():
                break
            token = torch.where(token < self.embedding.num_embeddings, token,
                                torch.ones_like(token))
        return torch.stack(result, 1)


def batchify(rows, vocab, source_max, target_max, pointer=False):
    sources = [encode(r["source"], vocab, source_max) or [1] for r in rows]
    targets = [encode(r["reference"], vocab, target_max, target=True) for r in rows]
    source_extended, target_extended, oov_lists = [], [], []
    if pointer:
        for row, source_ids, target_ids in zip(rows, sources, targets):
            oov = []
            ext_source = []
            for token in tokenize(row["source"])[:source_max]:
                base = vocab.get(token)
                if base is None:
                    if token not in oov:
                        oov.append(token)
                    ext_source.append(len(vocab) + oov.index(token))
                else:
                    ext_source.append(base)
            ext_target = [2]
            for token in tokenize(row["reference"])[:target_max - 2]:
                ext_target.append(vocab.get(token, len(vocab) + oov.index(token)
                                            if token in oov else 1))
            ext_target.append(3)
            source_extended.append(ext_source or [1])
            target_extended.append(ext_target)
            oov_lists.append(oov)
    sl = torch.tensor([len(x) for x in sources])
    active_targets = target_extended if pointer else targets
    tl = max(map(len, active_targets))
    src = torch.zeros((len(rows), int(sl.max())), dtype=torch.long)
    tgt = torch.zeros((len(rows), tl), dtype=torch.long)
    src_ext = torch.zeros_like(src) if pointer else None
    for i, (s, t) in enumerate(zip(sources, targets)):
        src[i, :len(s)] = torch.tensor(s)
        actual_target = target_extended[i] if pointer else t
        tgt[i, :len(actual_target)] = torch.tensor(actual_target)
        if pointer:
            src_ext[i, :len(source_extended[i])] = torch.tensor(source_extended[i])
    return (src, src_ext, sl, tgt, oov_lists) if pointer else (src, sl, tgt)


def train_lstm(dataset="cnn_dailymail", root=Path("."), epochs=20, train_records=30000,
               batch_size=128, source_max=400, target_max=64, embedding=256,
               hidden=256, dropout=0.3, lr=2e-3, patience=3, min_delta=1e-3,
               coverage_lambda=1.0, seed=42, device_name="cuda", model_type="lstm"):
    torch.manual_seed(seed)
    device = select_device(device_name)
    print(f"Training device: {device}" +
          (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    train = load_split(dataset, "train", root)
    validation = load_split(dataset, "validation", root)
    source_train_count = len(train)
    if train_records and train_records < source_train_count:
        selected = sorted(random.Random(seed).sample(range(source_train_count), train_records))
        train = [train[i] for i in selected]
    run_name = "pointer_generator" if model_type == "pointer" else "lstm"
    subset_path = root / "artifacts" / "runs" / dataset / run_name / "training_subset.json"
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    subset_path.write_text(json.dumps({"seed": seed, "selected_count": len(train),
                                      "source_training_count": source_train_count,
                                      "ids": [r["id"] for r in train]}), encoding="utf-8")
    vocab = make_vocab(train, max_vocab=30000)
    model_class = PointerGeneratorLSTM if model_type == "pointer" else AttentionLSTM
    model = model_class(len(vocab), embedding, hidden, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.NLLLoss(ignore_index=0) if model_type == "pointer" else nn.CrossEntropyLoss(ignore_index=0)
    output = root / "artifacts" / "runs" / dataset / run_name
    output.mkdir(parents=True, exist_ok=True)
    with (output / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    config = {"dataset": dataset, "seed": seed, "max_vocab": len(vocab),
              "source_max": source_max, "target_max": target_max, "embedding": embedding,
              "hidden": hidden, "dropout": dropout, "batch_size": batch_size, "lr": lr,
              "device": str(device), "model_type": model_type, "min_delta": min_delta,
              "coverage_lambda": coverage_lambda}
    best, stale = float("inf"), 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        order = torch.randperm(len(train)).tolist()
        starts = range(0, len(order), batch_size)
        if tqdm is not None:
            starts = tqdm(starts, total=(len(order) + batch_size - 1) // batch_size,
                          desc=f"Epoch {epoch}/{epochs} train", unit="batch", leave=False)
        for start in starts:
            rows = [train[i] for i in order[start:start + batch_size]]
            batch = batchify(rows, vocab, source_max, target_max, pointer=model_type == "pointer")
            if model_type == "pointer":
                src, src_ext, lengths, tgt, oov = batch
                output_size = len(vocab) + max(map(len, oov), default=0)
            else:
                src, lengths, tgt = batch
            src, lengths, tgt = src.to(device), lengths.to(device), tgt.to(device)
            optimizer.zero_grad(set_to_none=True)
            if model_type == "pointer":
                distribution, coverage_loss = model(src, src_ext.to(device), lengths, tgt, output_size)
                cross_entropy = criterion(distribution[:, :, :].clamp_min(1e-12).log().reshape(-1, output_size),
                                          tgt[:, 1:].reshape(-1))
            else:
                logits, coverage_loss = model(src, lengths, tgt)
                cross_entropy = criterion(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
            loss = cross_entropy + coverage_lambda * coverage_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(rows)
            count += len(rows)
        train_loss = total / max(count, 1)
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            starts = range(0, len(validation), batch_size)
            if tqdm is not None:
                starts = tqdm(starts, total=(len(validation) + batch_size - 1) // batch_size,
                              desc=f"Epoch {epoch}/{epochs} validation", unit="batch", leave=False)
            for start in starts:
                rows = validation[start:start + batch_size]
                batch = batchify(rows, vocab, source_max, target_max, pointer=model_type == "pointer")
                if model_type == "pointer":
                    src, src_ext, lengths, tgt, oov = batch
                    output_size = len(vocab) + max(map(len, oov), default=0)
                else:
                    src, lengths, tgt = batch
                src, lengths, tgt = src.to(device), lengths.to(device), tgt.to(device)
                if model_type == "pointer":
                    distribution, coverage_loss = model(src, src_ext.to(device), lengths, tgt, output_size)
                    cross_entropy = criterion(distribution.clamp_min(1e-12).log().reshape(-1, output_size),
                                              tgt[:, 1:].reshape(-1))
                else:
                    logits, coverage_loss = model(src, lengths, tgt)
                    cross_entropy = criterion(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
                loss = cross_entropy + coverage_lambda * coverage_loss
                total += loss.item() * len(rows)
                count += len(rows)
        val_loss = total / max(count, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "vocab": vocab, "config": config, "epoch": epoch,
                      "train_loss": train_loss, "validation_loss": val_loss}
        torch.save(checkpoint, output / "latest.pt")
        if val_loss < best - min_delta:
            best, stale = val_loss, 0
            torch.save(checkpoint, output / "best.pt")
        else:
            stale += 1
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} validation_loss={val_loss:.4f}")
        if stale >= patience:
            break
    best_path = output / "best.pt"
    if not best_path.exists():
        raise RuntimeError("Training ended without producing a best checkpoint")
    shutil.copy2(best_path, output / "final.pt")
    print(f"Final inference checkpoint saved to {output / 'final.pt'}")
    return output


@torch.inference_mode()
def predict_lstm(dataset, split, root=Path("."), batch_size=32, device_name="cuda"):
    """Reload best LSTM checkpoint and write aligned split predictions."""
    device = select_device(device_name)
    checkpoint_path = root / "artifacts" / "runs" / dataset / "lstm" / "final.pt"
    if not checkpoint_path.exists():
        checkpoint_path = checkpoint_path.with_name("best.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config, vocab = checkpoint["config"], checkpoint["vocab"]
    inverse_vocab = {i: token for token, i in vocab.items()}
    model = AttentionLSTM(len(vocab), config["embedding"], config["hidden"], config["dropout"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    records = load_split(dataset, split, root)
    output = root / "artifacts" / "runs" / dataset / f"{split}_lstm.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for start in range(0, len(records), batch_size):
            rows = records[start:start + batch_size]
            src, lengths, _ = batchify(rows, vocab, config["source_max"], config["target_max"])
            generated = model.generate(src.to(device), lengths.to(device), config["target_max"]).cpu().tolist()
            for row, ids in zip(rows, generated):
                tokens = []
                for token_id in ids:
                    if token_id == 3:
                        break
                    if token_id not in (0, 2):
                        tokens.append(inverse_vocab.get(token_id, UNK))
                prediction = " ".join(tokens)
                stream.write(json.dumps({"id": row["id"], "reference": row["reference"],
                                         "lstm": prediction}, ensure_ascii=False) + "\n")
    return output, len(records)


@torch.inference_mode()
def load_lstm_checkpoint(dataset="cnn_dailymail", root=Path("."), device_name="cuda",
                         checkpoint_name="final.pt", model_type="lstm"):
    """Load a saved model once for repeated interactive inference."""
    device = select_device(device_name)
    run_name = "pointer_generator" if model_type == "pointer" else "lstm"
    checkpoint_path = root / "artifacts" / "runs" / dataset / run_name / checkpoint_name
    if not checkpoint_path.exists():
        if checkpoint_name == "final.pt":
            checkpoint_path = checkpoint_path.with_name("best.pt")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config, vocab = checkpoint["config"], checkpoint["vocab"]
    inverse_vocab = {i: token for token, i in vocab.items()}
    model_class = PointerGeneratorLSTM if config.get("model_type") == "pointer" else AttentionLSTM
    model = model_class(len(vocab), config["embedding"], config["hidden"], config["dropout"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, vocab, config, device, checkpoint


@torch.inference_mode()
def summarize_with_model(text, model, vocab, config, device):
    inverse_vocab = {index: token for token, index in vocab.items()}
    if config.get("model_type") == "pointer":
        source_tokens = tokenize(text)[:config["source_max"]]
        oov = []
        ext_ids = []
        base_ids = []
        for token in source_tokens:
            base_ids.append(vocab.get(token, 1))
            if token in vocab:
                ext_ids.append(vocab[token])
            else:
                if token not in oov:
                    oov.append(token)
                ext_ids.append(len(vocab) + oov.index(token))
        if not base_ids:
            base_ids, ext_ids = [1], [1]
        src = torch.tensor([base_ids], dtype=torch.long, device=device)
        src_ext = torch.tensor([ext_ids], dtype=torch.long, device=device)
        generated = model.generate_pointer(
            src, src_ext, torch.tensor([len(base_ids)], device=device),
            config["target_max"], len(vocab) + len(oov))[0].tolist()
        return " ".join(
            inverse_vocab.get(i, oov[i - len(vocab)] if i >= len(vocab) else UNK)
            for i in generated if i not in (0, 2, 3)
        )
    ids = encode(text, vocab, config["source_max"]) or [1]
    src = torch.tensor([ids], dtype=torch.long, device=device)
    generated = model.generate(src, torch.tensor([len(ids)], device=device),
                               config["target_max"])[0].tolist()
    tokens = []
    for token_id in generated:
        if token_id == 3:
            break
        if token_id not in (0, 2):
            tokens.append(inverse_vocab.get(token_id, UNK))
    return " ".join(tokens)


def summarize_lstm(text, dataset="cnn_dailymail", root=Path("."), device_name="cuda",
                   checkpoint_name="final.pt", model_type="lstm"):
    """Generate one summary using a saved LSTM inference checkpoint."""
    model, vocab, config, device, _ = load_lstm_checkpoint(
        dataset, root, device_name, checkpoint_name, model_type)
    return summarize_with_model(text, model, vocab, config, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cnn_dailymail")
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--train-lstm", action="store_true")
    parser.add_argument("--model", choices=("lstm", "pointer"), default="lstm")
    parser.add_argument("--predict-lstm", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-records", type=int, default=30000,
                        help="Deterministic training subset size. Use 0 for the full training split.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--source-max", type=int, default=400)
    parser.add_argument("--target-max", type=int, default=64)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.train_lstm:
        print(f"Saved run to {train_lstm(args.dataset, train_records=args.train_records or None, batch_size=args.batch_size, epochs=args.epochs, source_max=args.source_max, target_max=args.target_max, patience=args.patience, device_name=args.device, model_type=args.model)}")
    elif args.predict_lstm and args.split:
        output, count = predict_lstm(args.dataset, args.split)
        print(f"Wrote {count} LSTM predictions to {output}")
    elif args.split:
        output, count = predict_split(args.dataset, args.split)
        print(f"Wrote {count} Lead-3 predictions to {output}")
    else:
        parser.error("Choose --train-lstm or --split")


if __name__ == "__main__":
    main()
