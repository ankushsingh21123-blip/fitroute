"""Offline integrity and arithmetic checks. Python 3.12, no third-party imports."""
import csv
import hashlib
import json
from pathlib import Path

from dataset import LABELS, dataset

ROOT = Path(__file__).resolve().parent


def records(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def digest(name):
    with (ROOT / name).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    rows = records("data/requests.csv")
    assert rows == dataset(), "Rebuild the dataset with python dataset.py"
    key = lambda row: (row["split"], row["family"], row["item"])
    gold = {key(r): r["label"] for r in rows if r["split"] != "train"}
    predictions = records("results/predictions.csv")
    assert len(predictions) == len(gold) == 1728
    assert {key(p): p["gold"] for p in predictions} == gold
    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    export = json.loads((ROOT / "results/onnx.json").read_text(encoding="utf-8"))
    assert metrics["labels"] == LABELS
    assert digest("model/fitroute.safetensors") == metrics["adapter_sha256"]
    assert digest("docs/fitroute.onnx") == export["sha256"]
    for name, splits in metrics["scores"].items():
        for split, result in splits.items():
            matrix = [[0 for _ in LABELS] for _ in LABELS]
            for row in predictions:
                if row["split"] == split:
                    matrix[LABELS.index(row["gold"])][LABELS.index(row[name])] += 1
            assert matrix == result["confusion"]
            correct = sum(row[i] for i, row in enumerate(matrix))
            assert correct == result["correct"]
            assert correct / result["n"] == result["accuracy"]
            f1 = [2 * row[i] / (sum(row) + sum(col[i] for col in matrix))
                  for i, row in enumerate(matrix)]
            assert abs(sum(f1) / len(f1) - result["macro_f1"]) < 1e-10
    print(f"Verified {len(rows)} synthetic records, {len(predictions)} test cases, "
          f"{len(metrics['scores'])} systems and both file digests.")


if __name__ == "__main__":
    main()
