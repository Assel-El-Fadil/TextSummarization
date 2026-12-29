"""Train the LSTM, plot learning curves, and inspect a validation example."""

import argparse
import json
from pathlib import Path

import torch

from .data import load_split
from .models import select_device, summarize_lstm, tokenize, train_lstm


def plot_history(history_path, output_path, show=True):
    """Save train and validation loss curves, and display when available."""
    import matplotlib
    if not (show and (matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "template"))):
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    history = json.loads(history_path.read_text(encoding="utf-8"))
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Training loss")
    ax.plot(epochs, [row["validation_loss"] for row in history], marker="o", label="Validation loss")
    ax.set(title="LSTM learning curves", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    if show:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
    return output_path


def show_validation_example(dataset, index, root=Path("."), device_name="cuda", vocab=None,
                            model_type="lstm"):
    records = load_split(dataset, "validation", root)
    if not records:
        raise ValueError("The validation split is empty")
    if index < 0 or index >= len(records):
        raise IndexError(f"Validation index must be between 0 and {len(records) - 1}")
    row = records[index]
    prediction = summarize_lstm(row["source"], dataset, root, device_name=device_name,
                                model_type=model_type)
    source_tokens = tokenize(row["source"])
    unseen = sum(token not in vocab for token in source_tokens) if vocab else 0
    unseen_rate = unseen / max(len(source_tokens), 1)
    print(f"Validation example {index + 1} of {len(records)}")
    print(f"ID: {row['id']}")
    print("\nARTICLE\n" + row["source"])
    print("\nLSTM SUMMARY\n" + prediction)
    print("\nREFERENCE SUMMARY\n" + row["reference"])
    print(f"\nVocabulary coverage: {len(source_tokens) - unseen}/{len(source_tokens)} article tokens "
          f"known ({unseen} unknown, {unseen_rate:.1%} unknown)")
    return row, prediction


def validation_review_loop(dataset, initial_index=1, root=Path("."), device_name="cuda",
                           model_type="lstm"):
    records = load_split(dataset, "validation", root)
    run_name = "pointer_generator" if model_type == "pointer" else "lstm"
    vocab_path = root / "artifacts" / "runs" / dataset / run_name / "vocab.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    show_validation_example(dataset, initial_index - 1, root, device_name, vocab, model_type)
    while True:
        try:
            answer = input(f"Validation example index (1-{len(records)}, 0 to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting validation review.")
            break
        try:
            index = int(answer)
        except ValueError:
            print("Enter a whole-number index, or 0 to quit.")
            continue
        if index == 0:
            print("Exiting validation review.")
            break
        if not 1 <= index <= len(records):
            print(f"Index must be between 1 and {len(records)}.")
            continue
        show_validation_example(dataset, index - 1, root, device_name, vocab, model_type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cnn_dailymail")
    parser.add_argument("--model", choices=("lstm", "pointer"), default="lstm")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-records", type=int, default=30000,
                        help="Seeded subset from the full train split. Use 0 for all records.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--source-max", type=int, default=400)
    parser.add_argument("--target-max", type=int, default=64)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--example-index", type=int, default=1,
                        help="One-based validation record to display first")
    parser.add_argument("--no-show", action="store_true", help="Save the chart without opening a plot window")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Training and example inference device. CUDA is required by default.")
    args = parser.parse_args()

    run_name = "pointer_generator" if args.model == "pointer" else "lstm"
    run_dir = Path("artifacts") / "runs" / args.dataset / run_name
    device = select_device(args.device)
    print(f"Using {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    train_lstm(args.dataset, epochs=args.epochs, train_records=args.train_records or None,
               batch_size=args.batch_size,
               source_max=args.source_max, target_max=args.target_max, patience=args.patience,
               device_name=args.device, model_type=args.model)
    chart = plot_history(run_dir / "history.json", run_dir / "learning_curves.png",
                         show=not args.no_show)
    print(f"Learning curves saved to {chart}")
    validation_review_loop(args.dataset, args.example_index, device_name=args.device,
                           model_type=args.model)


if __name__ == "__main__":
    main()
