"""Train upper MiniLM block, compare matched controls and record all predictions."""
import argparse
import copy
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.nn import functional as F

from dataset import LABELS, dataset
from fitroute import ADAPTER, BASE, REVISION, Encoder

ROOT = Path(__file__).resolve().parent
SEEDS = (13, 37, 71)
RELEASE_SEED = SEEDS[0]
SPLITS = ("new_item", "new_wording", "both_new")
N = len(LABELS)


def episodes(train, seed, mode):
    """Each of 12 cycles covers each wording once per class and role."""
    rng = random.Random(seed)
    groups = {}
    for row in train:
        groups.setdefault(row["family"], []).append(row["text"])
    by_label = [[k for k in groups if k.startswith(label + ".")] for label in LABELS]
    for _ in range(12):
        for families in by_label:
            rng.shuffle(families)
        for start in range(0, 12, 3):
            support, query = [], []
            for families in by_label:
                for i in range(start, start + 3):
                    j = i if mode == "repeated" else (i + 3) % 12
                    a, b = rng.sample(range(8), 2)
                    support.append(groups[families[i]][a])
                    query.append(groups[families[j]][b])
            yield support + query


def train_model(enc, train, seed, mode):
    torch.manual_seed(seed)
    enc.last.requires_grad_(True)
    enc.last.train()
    optimizer = torch.optim.AdamW(enc.last.parameters(), lr=5e-5, weight_decay=0.01)
    labels = torch.arange(N).repeat_interleave(3)
    for batch in episodes(train, seed, mode):
        optimizer.zero_grad(set_to_none=True)
        support, query = enc.batch(batch).chunk(2)
        centroids = F.normalize(support.view(N, 3, -1).mean(1), dim=1)
        logits = query @ centroids.T / 0.07
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
    enc.model.eval()


def metric(y, pred):
    return {
        "n": len(y),
        "correct": int((y == pred).sum()),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "confusion": confusion_matrix(y, pred, labels=list(range(N))).tolist(),
    }


def bootstrap(y, reference, treatment):
    """Paired, intent-stratified bootstrap of 72 wording groups, eight items per group."""
    delta = ((treatment == y).astype(float) - (reference == y)).reshape(N, 12, 8).mean(2)
    rng = np.random.default_rng(137)
    samples = rng.integers(0, 12, size=(10000, N, 12))
    means = delta[np.arange(N)[None, :, None], samples].mean((1, 2))
    return {"accuracy_delta": float(delta.mean()),
            "percentile_interval": np.quantile(means, [0.025, 0.975]).tolist()}


def experiment(base):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    ADAPTER.parent.mkdir(exist_ok=True)
    rows = dataset()
    train = [r for r in rows if r["split"] == "train"]
    tests = [r for s in SPLITS for r in rows if r["split"] == s]
    x_train = [r["text"] for r in train]
    x_test = [r["text"] for r in tests]
    y_train = np.array([LABELS.index(r["label"]) for r in train])
    y_test = np.array([LABELS.index(r["label"]) for r in tests])
    which = np.array([r["split"] for r in tests])
    assert len(train) == 576 and len(tests) == 1728
    for i in range(0, len(tests), 8):
        assert len({t["family"] for t in tests[i:i + 8]}) == 1

    predictions, scores = {}, {}
    def record(name, pred):
        predictions[name] = pred
        scores[name] = {s: metric(y_test[which == s], pred[which == s]) for s in SPLITS}
        print(name, {s: scores[name][s]["correct"] for s in SPLITS}, flush=True)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    baseline = LogisticRegression(C=4, max_iter=1000).fit(
        vectorizer.fit_transform(x_train), y_train)
    record("tfidf", baseline.predict(vectorizer.transform(x_test)))

    enc = Encoder(base)
    original = copy.deepcopy(enc.last.state_dict())
    def evaluate():
        train_vectors = enc.embed(x_train)
        centers = F.normalize(torch.stack([
            train_vectors[y_train == c].mean(0) for c in range(N)
        ]), dim=1)
        predicted = (enc.embed(x_test) @ centers.T).argmax(dim=1).numpy()
        return centers, predicted

    _, frozen = evaluate()
    record("frozen", frozen)
    for mode in ("repeated", "disjoint"):
        for seed in SEEDS:
            enc.last.load_state_dict(original)
            train_model(enc, train, seed, mode)
            centers, predicted = evaluate()
            record(f"{mode}_{seed}", predicted)
            if seed == RELEASE_SEED and mode == "disjoint":
                save_file({**enc.last.state_dict(), "centroids": centers}, str(ADAPTER),
                          metadata={"base": BASE, "revision": REVISION,
                                    "seed": str(seed), "labels": json.dumps(LABELS)})
    centers = enc.load()
    replay = (enc.embed(x_test) @ centers.T).argmax(1).numpy()
    official = f"disjoint_{RELEASE_SEED}"
    assert np.array_equal(replay, predictions[official]), "Reloaded model predictions changed"
    stats = {}
    for split in SPLITS:
        mask = which == split
        stats[split] = {ref: bootstrap(y_test[mask], predictions[ref][mask], replay[mask])
                        for ref in ("tfidf", "frozen", f"repeated_{RELEASE_SEED}")}

    with (results / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "family", "item", "gold", *predictions.keys()])
        for i, row in enumerate(tests):
            writer.writerow([row["split"], row["family"], row["item"], row["label"],
                             *(LABELS[pred[i]] for pred in predictions.values())])
    summary = {"labels": LABELS, "release": official,
               "last_block_parameters": sum(p.numel() for p in enc.last.parameters()),
               "total_parameters": sum(p.numel() for p in enc.model.parameters()),
               "adapter_sha256": hashlib.sha256(ADAPTER.read_bytes()).hexdigest(),
               "scores": scores, "paired_release_minus_baseline": stats}
    (results / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Reload matched all predictions. Results saved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Local path to pinned base model for offline training.")
    experiment(parser.parse_args().base)
