"""Classify short English support messages with the packaged ONNX model on CPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import BertWordPieceTokenizer

from dataset import LABELS

ROOT = Path(__file__).resolve().parent
VOCAB_SHA = '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'


class Router:
    """No Hub login, network access or base-model download required."""

    def __init__(self):
        graph = ROOT / "docs/fitroute.onnx"
        vocab = ROOT / "docs/vocab.txt"
        self.reference = json.loads((ROOT / "results/onnx.json").read_text(encoding="utf-8"))
        with graph.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != self.reference["sha256"]:
                raise ValueError("The ONNX file does not match the release digest.")
        if hashlib.sha256(vocab.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != VOCAB_SHA:
            raise ValueError("The tokenizer vocabulary does not match the release.")
        words = vocab.read_text(encoding="utf-8").splitlines()
        self.tokenizer = BertWordPieceTokenizer({word: i for i, word in enumerate(words)}, lowercase=True)
        self.tokenizer.enable_truncation(max_length=48)
        self.tokenizer.enable_padding(length=48)
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(graph), sess_options=settings,
                                            providers=["CPUExecutionProvider"])

    def classify(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a non-empty support message.")
        enc = self.tokenizer.encode(text)
        feed = {"ids": np.array([enc.ids], dtype=np.int64),
                "mask": np.array([enc.attention_mask], dtype=np.int64)}
        scores = self.session.run(["cosine"], feed)[0][0]
        first, second = np.argsort(-scores, kind="stable")[:2]
        return {"intent": LABELS[first], "runner_up": LABELS[second],
                "cosine": round(float(scores[first]), 5),
                "margin": round(float(scores[first] - scores[second]), 5),
                "truncated": bool(enc.overflowing)}

    def check(self):
        """Compare all held-out labels with the published CPU reference counts."""
        totals = {name: {"correct": 0, "n": 0} for name in self.reference["scores"]}
        with (ROOT / "data/requests.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] == "train":
                    continue
                predicted = self.classify(row["text"])["intent"]
                counts = totals[row["split"]]
                counts["n"] += 1
                counts["correct"] += int(predicted == row["label"])
        mismatches = []
        for name, counts in totals.items():
            expected = self.reference["scores"][name]
            if any(expected[key] != value for key, value in counts.items()):
                mismatches.append(name)
            print(f"{name}: {counts['correct']}/{counts['n']} "
                  f"(CPU reference {expected['correct']}/{expected['n']})")
        if mismatches:
            raise SystemExit("Different CPU counts for " + ", ".join(mismatches)
                             + ". Check the runtime, processor and data revision.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*", help="A quoted message, or several quoted messages.")
    parser.add_argument("--check", action="store_true", help="Re-run 1,728 synthetic cases.")
    args = parser.parse_args()
    if (not args.check and not args.text) or any(not x.strip() for x in args.text):
        parser.error("Provide non-empty support messages or --check.")
    router = Router()
    for text in args.text:
        print(json.dumps(router.classify(text)))
    if args.check:
        router.check()
