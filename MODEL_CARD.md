---
license: apache-2.0
language:
- en
base_model: sentence-transformers/paraphrase-MiniLM-L3-v2
pipeline_tag: text-classification
tags:
- onnx
- pytorch
- intent-classification
- synthetic-data
- retail
---

# FitRoute · model card

A prototype for classifying one short English clothing support message. The classifier always returns one of six intents, even for irrelevant or ambiguous input. No automated action is attached.

[Browser demo](https://ankushsingh21123-blip.github.io/fitroute/) · [Source and runnable Python](https://github.com/ankushsingh21123-blip/fitroute) · [Research note](https://github.com/ankushsingh21123-blip/fitroute/blob/main/PAPER.md)

## Artifacts

| File | How to use it |
| --- | --- |
| `model/fitroute.safetensors` | Replace the final transformer block of the pinned base and load the six centroids via `fitroute.py`. This is a partial checkpoint. |
| `docs/fitroute.onnx` | Complete dynamic-int8 model with cosine outputs. Use the included vocabulary and `docs/tokenize.mjs` or the pinned Hugging Face tokenizer. |
| `results/metrics.json` | Full-precision per-seed metrics and uncertainty estimates. |
| `results/onnx.json` | Fixed-shape quantized model comparison on ONNX Runtime CPU. |

### Offline inference

Download the full repository, including the ONNX file under `docs/`. In Python 3.12, use the following commands from the extracted directory.

```sh
python -m pip install -r requirements-offline.txt
python offline.py "Can I try the denim coat in my apartment before I pay?"
python offline.py --check
```

This path uses the bundled vocabulary and CPU graph. After installing dependencies you can disconnect from the network. The first command that runs the model should predict `home_trial`. The check reruns all 1,728 held-out examples. A separate spot check about reimbursement for a linen overshirt incorrectly returned `exchange`. Keep human review for ambiguous questions.

FitRoute uses a custom centroid classifier. The partial weights require the loader below and cannot be loaded directly with `AutoModelForSequenceClassification`. The ONNX file already contains the full inference graph.

### Full-precision Python example

From a local copy of the repository, install the dependencies in `requirements.txt`, then run the following.

```python
from fitroute import Encoder, rank

encoder = Encoder()
centers = encoder.load()
print(rank(encoder, centers, "Could I try the jacket on at home?"))
```

The ONNX inputs `ids` and `mask` each use int64 shape `[1, 48]`. Start with [CLS], keep up to 46 wordpieces, add [SEP], then pad with zeros. The `cosine` output has shape `[1, 6]`. Select the largest value. The six output positions correspond to the following labels, in order.

| Index | Intent | What it means |
| ---: | --- | --- |
| 0 | availability | Check local stock before purchase. |
| 1 | home_trial | Try a garment before committing. |
| 2 | delivery_status | Locate an order already placed. |
| 3 | exchange | Replace a purchased article with another. |
| 4 | return_pickup | Hand a purchase back to the seller. |
| 5 | refund_status | Trace repayment after cancellation or return. |

## Training and evaluation

[MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc) provides 384-dimensional representations. Training updates 1,774,464 of 17,389,824 parameters in its last block using episodic cross-entropy. The classifier uses six normalized class means estimated from all 576 training requests.

The release uses the disjoint-wording variant and seed 13. In each training episode, query messages and support messages use different templates. See [the experiment](experiment.py) for the exact optimizer, sampler and fixed seeds.

| Synthetic test condition | FP32 accuracy | FP32 macro-F1 | Int8 CPU accuracy |
| --- | ---: | ---: | ---: |
| New products only | 565/576 | 0.981 | 567/576 |
| New phrasing only | 446/576 | 0.772 | 431/576 |
| Both new | 434/576 | 0.752 | 436/576 |

The browser uses the int8 file and a small English tokenizer. The reported int8 results were measured with ONNX Runtime for Python using the base tokenizer. Browser implementations may differ. Similarity and margin are uncalibrated. The model has no "unknown" class.

## Scope and risks

This is a learning and evaluation artifact. No live orders, private messages, catalog records or customer profiles were used. The 2,304 synthetic sentences share just 144 templates. Training and evaluation use the same label definitions and writing style. Production accuracy is unknown.

Do not use this model alone to decide eligibility, approve refunds, change accounts, or make delivery commitments. It frequently confuses availability with trials and delivery complaints with refund requests. Negation, code-switching, long messages, multiple requests, spelling variation and unrelated messages remain unvalidated. Human review and an independently labeled evaluation set are needed for real use.

## Integrity

| Artifact | SHA-256 |
| --- | --- |
| Source model weights | `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433` |
| Released final block and class means | `b287758959761567baf76c8d0c817f80db74d49cff266ed63adf1b5cc9ed35ec` |
| Int8 ONNX graph | `80bc36ffcb66528057a4fd12ee7a07a0d6419064576720470430ae7e721ceda8` |

FitRoute uses the [Apache 2.0 license](LICENSE). [Third-party notices](NOTICE.md) cover the base model, tokenizer and browser runtime. The dataset, implementation and report were developed with AI assistance.
