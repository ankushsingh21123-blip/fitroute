"""Route one English fashion enquiry using MiniLM and fitted class centroids."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from dataset import LABELS

BASE = "sentence-transformers/paraphrase-MiniLM-L3-v2"
REVISION = "4ca70771034acceecb2e72475f72050fcdde4ddc"
SHA256 = "cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433"
ADAPTER = Path(__file__).resolve().parent / "model" / "fitroute.safetensors"
MAX_LEN = 48


class Encoder:
    def __init__(self, local_base=None):
        source = local_base or snapshot_download(
            BASE, revision=REVISION, allow_patterns=[
                "config.json", "tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "vocab.txt", "model.safetensors",
            ],
        )
        with (Path(source) / "model.safetensors").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != SHA256:
                raise ValueError("Base weight digest differs from the reference checkpoint.")
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.model = AutoModel.from_pretrained(source, local_files_only=True, use_safetensors=True)
        self.model.eval()
        self.model.requires_grad_(False)
        self.last = self.model.encoder.layer[-1]

    def batch(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True,
                                max_length=MAX_LEN, return_tensors="pt")
        hidden = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        return F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)

    @torch.no_grad()
    def embed(self, texts):
        return torch.cat([self.batch(texts[i:i + 48]) for i in range(0, len(texts), 48)])

    def load(self, adapter=ADAPTER):
        checkpoint = load_file(str(adapter))
        centers = checkpoint.pop("centroids")
        self.last.load_state_dict(checkpoint, strict=True)
        self.model.eval()
        return centers


def rank(encoder, centers, text):
    if not text.strip():
        raise ValueError("Provide a non-empty message.")
    similarities = (encoder.embed([text]) @ centers.T).flatten()
    values, idx = similarities.topk(2)
    return {"intent": LABELS[idx[0]], "runner_up": LABELS[idx[1]],
            "cosine": round(values[0].item(), 5),
            "margin": round((values[0] - values[1]).item(), 5)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="+", help="Quote each message separately.")
    parser.add_argument("--base", help="Local copy of the pinned model for offline use.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    encoder = Encoder(args.base)
    centers = encoder.load()
    for message in args.text:
        print(json.dumps(rank(encoder, centers, message)))
