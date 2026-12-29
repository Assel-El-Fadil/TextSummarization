import json
import random
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from textsummarizationnn.t5 import (
    DynamicSeq2SeqCollator,
    T5Summarizer,
    T5TrainConfig,
    TokenizedSummarizationDataset,
    compute_rouge,
    encode_with_truncation,
    predict_t5,
    prepare_source_text,
    select_subset,
    train_t5,
)


def _build_tiny_t5_and_tokenizer(target_dir: Path) -> Path:
    vocab = {
        "<pad>": 0,
        "</s>": 1,
        "<unk>": 2,
        "summarize:": 3,
        "Breaking": 4,
        "news": 5,
        "cat": 6,
        "sat": 7,
        "on": 8,
        "mat": 9,
        "today": 10,
        "rain": 11,
        "fell": 12,
        "softly": 13,
        "short": 14,
        "summary": 15,
        "café": 16,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="$A </s>",
        special_tokens=[("</s>", vocab["</s>"])],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="</s>",
    )
    config = T5Config(
        vocab_size=len(vocab),
        d_model=16,
        d_kv=8,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        decoder_start_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = T5ForConditionalGeneration(config)
    target_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target_dir)
    tokenizer.save_pretrained(target_dir)
    return target_dir


def _write_fake_dataset(root: Path, dataset: str = "cnn_dailymail") -> None:
    train_rows = [
        {"id": f"tr-{i}", "source": "Breaking news cat sat on mat today", "reference": "cat sat on mat", "dataset": dataset}
        for i in range(4)
    ]
    val_rows = [
        {"id": "va-0", "source": "Breaking news rain fell softly today", "reference": "rain fell softly", "dataset": dataset},
        {"id": "va-1", "source": "Breaking news cat sat today", "reference": "short summary", "dataset": dataset},
    ]
    test_rows = [
        {"id": "te-0", "source": "Breaking news café today", "reference": "short summary", "dataset": dataset},
    ]
    data_dir = root / "data" / dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train_rows, "validation": val_rows, "test": test_rows}
    for name, rows in splits.items():
        with (data_dir / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": dataset,
        "ids": {name: [r["id"] for r in rows] for name, rows in splits.items()},
    }
    split_dir = root / "artifacts" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / f"{dataset}.json").write_text(json.dumps(manifest), encoding="utf-8")


class T5UnitTests(unittest.TestCase):
    def test_prepare_source_text_and_validation(self):
        self.assertEqual(prepare_source_text("  Hello World! "), "summarize: Hello World!")
        with self.assertRaises(ValueError):
            prepare_source_text("   ")

    def test_select_subset_matches_lstm_sampling_rule(self):
        records = [{"id": str(i)} for i in range(100)]
        chosen = select_subset(records, 10, seed=42)
        expected = [records[i] for i in sorted(random.Random(42).sample(range(100), 10))]
        self.assertEqual(chosen, expected)

    def test_compute_rouge_scale_and_bounds(self):
        perfect = compute_rouge(["the cat sat on the mat"], ["the cat sat on the mat"])
        self.assertAlmostEqual(perfect["rouge1"], 100.0)
        self.assertAlmostEqual(perfect["rouge2"], 100.0)
        self.assertAlmostEqual(perfect["rougeL"], 100.0)
        zero = compute_rouge(["alpha beta"], ["gamma delta"])
        self.assertAlmostEqual(zero["rouge1"], 0.0)
        self.assertAlmostEqual(zero["rougeL"], 0.0)

    def test_truncation_dynamic_padding_and_label_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _build_tiny_t5_and_tokenizer(Path(tmp) / "tiny")
            tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
            ids, truncated, orig_len = encode_with_truncation(
                "summarize: Breaking news cat sat on mat today", tokenizer, max_length=5
            )
            self.assertTrue(truncated)
            self.assertEqual(len(ids), 5)
            self.assertEqual(ids[-1], tokenizer.eos_token_id)
            self.assertGreater(orig_len, 5)

            records = [
                {"id": "1", "source": "cat sat", "reference": "cat"},
                {"id": "2", "source": "Breaking news cat sat on mat today", "reference": "short summary today"},
            ]
            ds = TokenizedSummarizationDataset(records, tokenizer, source_max=6, label_max=6)
            self.assertEqual(ds.truncation_stats["source"]["truncated"], 1)
            batch = DynamicSeq2SeqCollator(tokenizer.pad_token_id)([ds[0], ds[1]])
            self.assertEqual(batch["input_ids"].shape, (2, 6))
            self.assertEqual(batch["attention_mask"][0, -1].item(), 0)
            self.assertEqual(batch["labels"][0, -1].item(), -100)
            # Dynamic padding should not pad a short batch up to source_max
            short_batch = DynamicSeq2SeqCollator(tokenizer.pad_token_id)([ds[0]])
            self.assertLess(short_batch["input_ids"].shape[1], 6)

    def test_train_reload_resume_predict_and_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _build_tiny_t5_and_tokenizer(root / "tiny_t5")
            _write_fake_dataset(root)

            cfg = T5TrainConfig(
                dataset="cnn_dailymail",
                model_name=str(model_dir),
                run_name="smoke",
                epochs=1,
                train_records=4,
                val_records=2,
                train_rouge_records=2,
                micro_batch_size=2,
                grad_accum=2,
                eval_batch_size=2,
                source_max=16,
                label_max=8,
                max_new_tokens=6,
                num_beams=2,
                lr=1e-3,
                patience=3,
                device_name="cpu",
                precision="fp32",
            )
            meta = train_t5(cfg, root=root)
            run_dir = root / "artifacts" / "runs" / "cnn_dailymail" / "t5" / "smoke"
            self.assertEqual(meta["status"], "completed")
            self.assertTrue((run_dir / "best" / "config.json").exists())
            self.assertTrue((run_dir / "latest" / "trainer_state.pt").exists())
            self.assertTrue((run_dir / "history.json").exists())
            self.assertTrue((run_dir / "learning_curves.png").exists())
            self.assertTrue((root / "reports" / "t5" / "experiments.jsonl").exists())

            # Reloading twice should reproduce identical deterministic summaries.
            summarizer_a = T5Summarizer(run_dir, device_name="cpu", precision="fp32")
            summarizer_b = T5Summarizer(run_dir / "best", device_name="cpu", precision="fp32")
            out_a = summarizer_a.summarize("Breaking news café today " * 10)
            out_b = summarizer_b.summarize("Breaking news café today " * 10)
            self.assertEqual(out_a["summary"], out_b["summary"])
            self.assertTrue(out_a["truncated"])
            with self.assertRaises(ValueError):
                summarizer_a.summarize("   ")

            # Resume for a second epoch cleanly preserves history.
            cfg.epochs = 2
            train_t5(cfg, root=root, resume=True)
            history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history), 2)

            # Full-split prediction writes aligned JSONL with exact schema.
            pred_meta = predict_t5(
                dataset="cnn_dailymail",
                split="test",
                checkpoint=run_dir,
                root=root,
                batch_size=2,
                device_name="cpu",
                precision="fp32",
            )
            self.assertFalse(pred_meta["is_partial"])
            pred_path = root / "artifacts" / "runs" / "cnn_dailymail" / "test_t5.jsonl"
            rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(set(rows[0].keys()), {"id", "reference", "t5"})
            self.assertEqual(rows[0]["id"], "te-0")

            # Partial prediction writes to t5_partial/ and never overwrites full split output.
            partial_meta = predict_t5(
                dataset="cnn_dailymail",
                split="validation",
                checkpoint=run_dir,
                root=root,
                batch_size=2,
                max_records=1,
                device_name="cpu",
                precision="fp32",
            )
            self.assertTrue(partial_meta["is_partial"])
            self.assertIn("t5_partial", partial_meta["output"])


if __name__ == "__main__":
    unittest.main()
