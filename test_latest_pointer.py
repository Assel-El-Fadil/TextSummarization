"""Inspect summaries from the latest completed pointer-generator epoch."""

import json
from pathlib import Path

from textsummarizationnn.data import load_split
from textsummarizationnn.models import load_lstm_checkpoint, summarize_with_model, tokenize


def main():
    dataset = "cnn_dailymail"
    checkpoint_path = Path("artifacts/runs") / dataset / "pointer_generator" / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"No pointer-generator checkpoint at {checkpoint_path}. "
            "Training must finish at least one epoch first."
        )

    model, vocab, config, device, checkpoint = load_lstm_checkpoint(
        dataset, checkpoint_name="latest.pt", model_type="pointer")
    rows = load_split(dataset, "validation")
    print(f"Loaded latest pointer-generator checkpoint from completed epoch {checkpoint['epoch']}")
    print(f"Device: {device}")
    print(f"Vocabulary entries: {len(vocab):,}")
    print(f"Validation examples: {len(rows)}")

    def inspect(one_based_index):
        row = rows[one_based_index - 1]
        prediction = summarize_with_model(row["source"], model, vocab, config, device)
        tokens = tokenize(row["source"])[:config["source_max"]]
        unknown = sum(token not in vocab for token in tokens)
        print(f"\nValidation example {one_based_index}/{len(rows)} | ID: {row['id']}")
        print(f"Source vocabulary coverage: {len(tokens) - unknown}/{len(tokens)} "
              f"known ({unknown} unknown, {unknown / max(len(tokens), 1):.1%} unknown)")
        print("\nARTICLE\n" + row["source"])
        print("\nPOINTER-GENERATOR SUMMARY\n" + prediction)
        print("\nREFERENCE SUMMARY\n" + row["reference"])

    inspect(1)
    while True:
        try:
            answer = input(f"Validation index (1-{len(rows)}, 0 to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting validation review.")
            break
        try:
            index = int(answer)
        except ValueError:
            print("Enter a whole-number index, or 0 to quit.")
            continue
        if index == 0:
            break
        if not 1 <= index <= len(rows):
            print(f"Index must be between 1 and {len(rows)}.")
            continue
        inspect(index)


if __name__ == "__main__":
    main()
