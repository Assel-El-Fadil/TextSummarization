"""Prepare shared, reproducible news splits and exploratory reports."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

DATASETS = {
    "cnn_dailymail": ("abisee/cnn_dailymail", "3.0.0", "article", "highlights"),
    "xsum": ("EdinburghNLP/xsum", None, "document", "summary"),
}


def normalize(rows, source_key, reference_key, dataset):
    """Preserve each valid source row and its text for downstream evaluation."""
    records = []
    counts = Counter()
    for row in rows:
        source, reference = row.get(source_key), row.get(reference_key)
        if not isinstance(source, str) or not isinstance(reference, str) or not source.strip() or not reference.strip():
            counts["empty"] += 1
            continue
        digest = hashlib.sha256(" ".join(source.split()).encode()).hexdigest()
        records.append({"id": str(row.get("id") or digest), "source": source,
                        "reference": reference, "dataset": dataset})
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate record IDs")
    return records, dict(counts)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_split(dataset, split, root=Path(".")):
    """Load the saved split and check its IDs against the shared manifest."""
    if dataset not in DATASETS or split not in ("train", "validation", "test"):
        raise ValueError("Unknown dataset or split")
    manifest = json.loads((root / "artifacts" / "splits" / f"{dataset}.json").read_text(encoding="utf-8"))
    path = root / "data" / dataset / f"{split}.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if [r["id"] for r in rows] != manifest["ids"][split]:
        raise ValueError("Saved split does not match its manifest")
    return rows


def explore(records, output):
    """Analyze training data only; lengths use whitespace-delimited words."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = [len(r["source"].split()) for r in records]
    reference = [len(r["reference"].split()) for r in records]
    def describe(values):
        return {"min": min(values), "max": max(values), "mean": mean(values),
                "median": median(values)}
    report = {"count": len(records), "length_unit": "whitespace-separated words",
              "source": describe(source), "reference": describe(reference),
              "mean_compression_ratio": mean(a / b for a, b in zip(source, reference)),
              "replacement_character_records": sum("\ufffd" in r["source"] or "\ufffd" in r["reference"] for r in records)}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "exploration.json", report)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, values, title in zip(axes, (source, reference), ("Articles", "Summaries")):
        ax.hist(values, bins=40)
        ax.set(title=title, xlabel="Words", ylabel="Records")
    fig.tight_layout()
    fig.savefig(output / "lengths.png")
    plt.close(fig)
    return report


def prepare(dataset, root=Path("."), parquet_dir=None):
    """Use the downloaded train, validation and test parquet splits as provided."""
    repo, config, source_key, reference_key = DATASETS[dataset]
    from datasets import load_dataset

    directory = Path(parquet_dir) if parquet_dir else root / "data"
    train_files = sorted(directory.glob("train-*-of-*.parquet"))
    validation_files = sorted(directory.glob("validation-*-of-*.parquet"))
    test_files = sorted(directory.glob("test-*-of-*.parquet"))
    missing = [name for name, paths in (("train", train_files), ("validation", validation_files), ("test", test_files)) if not paths]
    if missing:
        raise FileNotFoundError(f"Missing local parquet split(s) in {directory}: {', '.join(missing)}")
    files = {"train": [str(p) for p in train_files],
             "validation": [str(p) for p in validation_files],
             "test": [str(p) for p in test_files]}
    corpus = load_dataset("parquet", data_files=files)
    revision = "local-parquet:" + ",".join(p.name for p in train_files + validation_files + test_files)
    splits, removed = {}, {}
    for name in ("train", "validation", "test"):
        splits[name], removed[name] = normalize(corpus[name], source_key, reference_key, dataset)
    ids = {name: [r["id"] for r in rows] for name, rows in splits.items()}
    manifest = {"dataset": dataset, "repository": repo, "config": config,
                "revision": revision, "source_split": "official parquet partitions",
                "counts": {name: len(rows) for name, rows in splits.items()},
                "removed_invalid": removed, "ids": ids}
    data_dir = root / "data" / dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (data_dir / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(root / "artifacts" / "splits" / f"{dataset}.json", manifest)
    return explore(splits["train"], root / "reports" / dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="cnn_dailymail")
    parser.add_argument("--parquet-dir", help="Directory containing train, validation and test parquet files (default: data/)")
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, parquet_dir=args.parquet_dir), indent=2))


if __name__ == "__main__":
    main()
