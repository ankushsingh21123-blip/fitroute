# FitRoute

**An experiment in routing fashion support messages.** Six intents, 144 English sentence templates, 16 products, one small transformer.

[Try the browser demo](https://ankushsingh21123-blip.github.io/fitroute/) · [Read the research note](PAPER.md) · [See the model card](MODEL_CARD.md) · [Inspect every prediction](results/predictions.csv)

> “Nobody has brought the raincoat I paid for earlier.”

This customer is asking where an order is. The model sends the message to refunds. The same error occurs with seven other products. A single missed phrase can account for eight errors, which is why the evaluation groups test messages by wording.

## The result that changed the comparison

Changing a product name while leaving the rest of the request intact makes the lexical baseline look unbeatable. Holding out the wording changes the ranking.

| Correct out of 576 synthetic requests per column | New product | New wording | Both new |
| --- | ---: | ---: | ---: |
| TF-IDF + logistic regression | **576** | 360 | 344 |
| Frozen MiniLM + class centroids | 546 | 419 | 413 |
| FitRoute, full precision, seed 13 | 565 | **446** | **434** |

On the last split, the released checkpoint reached 75.35% accuracy and 0.752 macro-F1. A second fine-tuning method was competitive. [All seeds, control conditions and intervals](PAPER.md#results) are included. These are closed-set, synthetic results. No customer conversations were used.

## Run offline on CPU

The repository includes the quantized model and tokenizer. Install the small inference environment with Python 3.12. Once the packages are installed, both commands below work without network access or a Hugging Face account.

```sh
python -m pip install -r requirements-offline.txt
python offline.py "Can I try the denim coat in my apartment before I pay?"
python offline.py --check
```

The first example returns `home_trial`. The second command replays all 1,728 held-out requests and compares the number of correct predictions on each split with [the CPU reference](results/onnx.json). The reference counts are 567, 431 and 436 out of 576. Quantization can change individual predictions.

One failure from a separate manual check was “Where is the reimbursement for my linen overshirt?” The CPU model returned `exchange`, although the customer is asking about a refund. This example is outside the benchmark. A cosine score is a similarity measure and the model always chooses one of six labels. Keep a person in control of any refund decision.

## Run the full-precision model

Use Python 3.12 and a virtual environment. The first run downloads the [pinned MiniLM base](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc). The tuned final transformer block and class centers ship in [one 7.1 MB file](model/fitroute.safetensors).

```sh
python -m pip install -r requirements.txt
python fitroute.py "Can I try the jacket at home before I decide?"
python fitroute.py "Can I swap my shirt for a larger one?" "When will my refund arrive?"
```

For a smaller CPU install, install torch 2.8.0 from the [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu) before installing the other requirements. To work offline, pass `--base PATH_TO_LOCAL_SNAPSHOT` to any model script. The base weight digest is checked at load time. Each prediction gives a label, runner-up, cosine similarity and the gap between the top two scores. There is no probability calibration or out-of-scope gate.

## Reproduce

```sh
python verify.py
python dataset.py
python experiment.py
python -m pip install onnx==1.19.1 onnxruntime==1.23.2
python export_web.py
python verify.py
```

Run in a fresh checkout to keep the reference artifacts intact. These scripts write `data/requests.csv`, `model/fitroute.safetensors`, `results/` and the ONNX model and vocabulary under `docs/`. The experiment runs on CPU, trains six variants, and checks the reloaded model against 1,728 predictions. Floating-point results can vary by platform.

To run the static demo without training, use `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [localhost](http://127.0.0.1:8000). The browser downloads model files and ONNX Runtime Web on first use. Inference runs on the device. The demo never sends the entered message to a server.

## What's included

- [Prompt source](data/prompts.txt) and [expanded CSV](data/requests.csv) with explicit split and wording IDs.
- [Training and evaluation](experiment.py), [machine-readable metrics](results/metrics.json), [ONNX parity report](results/onnx.json) and [offline integrity checks](verify.py).
- [Model limitations, provenance and file hashes](MODEL_CARD.md). This experiment makes no fulfillment, payment or account changes.

The code, synthetic dataset and modified model are provided under [Apache 2.0](LICENSE). The vendored ONNX Runtime Web files have [separate licenses](NOTICE.md). Created with AI coding and writing assistance.
