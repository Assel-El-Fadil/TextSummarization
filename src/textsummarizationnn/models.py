"""Lead-3 extractive baseline and prediction generation."""

import argparse
import json
from pathlib import Path

from .data import load_split


def lead3(text):
    """Return the first three NLTK-tokenized sentences, or all available."""
    if not isinstance(text, str) or not text.strip():
        return ""
    try:
        from nltk import sent_tokenize
        sentences = sent_tokenize(text)
    except LookupError as error:
        raise RuntimeError(
            "NLTK sentence data is missing. Install it with "
            "uv run python -c \"import nltk; nltk.download('punkt_tab')\""
        ) from error
    return " ".join(sentences[:3])


def predict_split(dataset, split, root=Path(".")):
    """Generate one Lead-3 output per saved split record."""
    records = load_split(dataset, split, root)
    predictions = []
    for row in records:
        predictions.append({
            "id": row["id"],
            "reference": row["reference"],
            "lead3": lead3(row["source"]),
        })
    output = root / "artifacts" / "runs" / dataset / f"{split}_lead3.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output, len(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cnn_dailymail")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    output, count = predict_split(args.dataset, args.split)
    print(f"Wrote {count} Lead-3 predictions to {output}")


if __name__ == "__main__":
    main()
