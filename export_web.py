"""Bake the updated block and six prototypes into a browser-sized ONNX file."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.nn import functional as F

from dataset import LABELS, dataset
from fitroute import MAX_LEN, Encoder


class Router(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.register_buffer("centers", enc.load())
        self.encoder = enc.model

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(pooled, dim=1) @ self.centers.T


def export(base):
    torch.set_num_threads(4)
    enc = Encoder(base)
    net = Router(enc).eval()
    web = Path(__file__).resolve().parent / "docs"
    web.mkdir(exist_ok=True)
    quant = web / "fitroute.onnx"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "fp32.onnx"
        ids = torch.ones((1, MAX_LEN), dtype=torch.long)
        with torch.no_grad():
            torch.onnx.export(net, (ids, ids), str(path), opset_version=17, dynamo=False,
                              input_names=["ids", "mask"], output_names=["cosine"])
        quantize_dynamic(path, quant, weight_type=QuantType.QInt8)
    enc.tokenizer.save_vocabulary(str(web))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(quant), sess_options=options, providers=["CPUExecutionProvider"])
    rows = [r for r in dataset() if r["split"] != "train"]
    batch = enc.tokenizer([r["text"] for r in rows], padding="max_length", max_length=MAX_LEN,
                          truncation=True, return_tensors="np")
    with torch.no_grad():
        reference = (enc.embed([r["text"] for r in rows]) @ net.centers.T).argmax(1).numpy()
    pred = []
    for i in range(len(rows)):
        data = {key: np.asarray(batch[field][i:i + 1], dtype=np.int64)
                for key, field in (("ids", "input_ids"), ("mask", "attention_mask"))}
        pred.append(int(session.run(None, data)[0].argmax()))
    splits = {}
    for split in ("new_item", "new_wording", "both_new"):
        indices = [i for i, r in enumerate(rows) if r["split"] == split]
        splits[split] = {
            "n": len(indices), "correct": sum(LABELS[pred[i]] == rows[i]["label"] for i in indices),
            "agreement_with_fp32": int(sum(pred[i] == reference[i] for i in indices)),
        }
    stats = {"bytes": quant.stat().st_size, "sha256": hashlib.sha256(quant.read_bytes()).hexdigest(),
             "runtime": "onnxruntime " + ort.__version__ + " CPU", "scores": splits}
    (web.parent / "results" / "onnx.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Local copy of the pinned base checkpoint.")
    export(parser.parse_args().base)
