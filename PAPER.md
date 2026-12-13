# When changing the product is too easy

### A controlled test of wording reuse in fashion support classification

**FitRoute · Ankush Singh · 13 December 2026**

Independent technical report. This is a reproducible synthetic experiment with AI-assisted data creation, implementation and writing. It has not undergone peer review.

[Interactive model](https://ankushsingh21123-blip.github.io/fitroute/) · [Dataset](data/requests.csv) · [Training code](experiment.py) · [Predictions](results/predictions.csv)

## Abstract

A support router can recognize a product name it has never seen and still miss the reason for a request. We study this distinction in a controlled six-intent task, independently holding out garment names and English sentence templates. A word-based logistic classifier scores 100% when only the garment changes, then falls to 59.72% when both change. On that harder split, a frozen MiniLM classifier reaches 71.70% and a fine-tuned checkpoint reaches 75.35%. Varying the wording inside each training episode yields no clear advantage over a matched training control. The practical recommendation is to report separate tests for catalog expansion and unfamiliar language, with uncertainty measured at the wording level.

## Question

Consider two requests.

> Where is the jacket I ordered?
>
> Nobody has brought the raincoat I paid for earlier.

Both ask about delivery. Replacing “jacket” with “raincoat” in the first request tests product substitution. The second request also changes the construction and introduces a payment cue. The difference matters because synthetic support datasets often contain many sentences derived from one pattern.

We ask two questions. First, how does evaluation by product substitution change the ranking of a lexical and a semantic model? Second, can a classifier generalize better if each training episode requires different phrasings for the same intent?

Prior work on [prototypical networks](https://arxiv.org/abs/1703.05175) motivates classification by distance to a class representation. [Zhang et al. (2021)](https://aclanthology.org/2021.emnlp-main.144/) study contrastive learning for intent detection. [Shen and Zhang (2026)](https://aclanthology.org/2026.emnlp-main.163/) examine synthetic data quality and diversity for fine-grained intents. We isolate one simpler variable, the reuse of a template within a training episode. We do not reproduce those papers' systems or compare scores across their benchmarks.

## Data and design

The dataset spans availability, home trials, delivery tracking, exchanges, return collection and refund status. Each intent has 24 synthetic English templates with one garment slot. We assign 12 templates per intent to training and reserve 12. A separate list divides 16 garment names into two sets of eight. Crossing both axes gives four equally sized cells.

| Wording | Products | Use | Rows |
| --- | --- | --- | ---: |
| Seen | Seen | Train | 576 |
| Seen | New | Catalog change | 576 |
| New | Seen | Language change | 576 |
| New | New | Joint change | 576 |

Every template appears with every product. No complete sentence occurs in two cells. Separate templates may share vocabulary and meaning. The distinction is exact template identity, without a guarantee of semantic novelty. The dataset contains no customer records. Its source is [144 AI-assisted English prompts](data/prompts.txt) with labels assigned during construction.

The joint-change split is the main comparison. Each condition has 72 wording families of eight rows. Accuracy counts correct top-one predictions. Macro-F1 averages the six class F1 scores with equal weight.

## Models

**Lexical control.** A TF-IDF vectorizer uses word unigrams and bigrams with sublinear term frequency. Multinomial logistic regression uses C = 4. The training split alone supplies the vocabulary and document frequencies.

**Frozen semantic control.** The [three-layer MiniLM checkpoint](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc) supplies 384-dimensional token vectors. We average non-padding vectors, normalize each sentence vector to unit length, then normalize each class mean. The highest cosine similarity selects the class.

**Two fine-tuning conditions.** We update only the final encoder block, or 1,774,464 parameters. Each of 48 episodes contains three support and three query examples per intent. The support examples define temporary class centers. Queries minimize cross-entropy on cosine similarities divided by 0.07. AdamW uses learning rate 0.00005 and weight decay 0.01. Gradients flow through both the support and query vectors.

- In the repeated condition, each query shares its template with its paired support example, with a different garment.
- In the disjoint condition, queries come from a different group of three templates for that intent. Paired products still differ.

Each cycle of four episodes uses every training template once in each role. After training, we recompute centroids from all training messages. Both variants use seeds 13, 37 and 71. The release uses the first disjoint seed, 13, fixed in the experiment script. No validation-driven checkpoint selection or threshold tuning was performed.

## Results

| Method | New product | New wording | Both new | Macro-F1, both new |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 100.00% | 62.50% | 59.72% | 0.590 |
| Frozen MiniLM | 94.79% | 72.74% | 71.70% | 0.712 |
| Repeated, 13 | 97.22% | 79.51% | 75.87% | 0.756 |
| Repeated, 37 | 97.22% | 79.34% | 73.78% | 0.734 |
| Repeated, 71 | 96.88% | 80.56% | 76.39% | 0.761 |
| **Disjoint, 13 (release)** | **98.09%** | **77.43%** | **75.35%** | **0.752** |
| Disjoint, 37 | 98.09% | 78.65% | 75.87% | 0.757 |
| Disjoint, 71 | 98.09% | 79.69% | 75.87% | 0.757 |

The lexical control leads the released model by 1.91 percentage points on new products alone. On joint change, the released model leads the lexical control by 15.63 points. The same design choice changes the conclusion about which method performs better.

On the joint-change split, mean accuracy across the three seeds is 75.35% for repeated wording and 75.69% for disjoint wording. In the wording-only test, the repeated method leads by 1.21 points on average. These results give little reason to prefer the disjoint sampler on accuracy alone.

### Uncertainty

The 576 rows in a condition reuse the same 72 templates. We resample 12 template families with replacement within each intent, keeping all eight product variants together. All models receive the same resampled families. For each of 10,000 draws we calculate the paired accuracy difference. The following are the 2.5th and 97.5th percentiles for the released seed on the joint-change split.

| Release minus comparison | Difference in percentage points | Bootstrap interval |
| --- | ---: | ---: |
| TF-IDF | +15.63 | +4.69 to +26.91 |
| Frozen MiniLM | +3.65 | +0.87 to +6.60 |
| Repeated, 13 | −0.52 | −2.78 to +1.74 |

These intervals describe variation over the available templates, conditional on the products, seed and label set. Related templates may remain correlated. The intervals cannot estimate field performance or uncertainty across model initializations. The [metrics file](results/metrics.json) includes every confusion matrix and comparison.

## Where errors concentrate

On the joint-change split, the released model correctly routes 58 of 96 home-trial requests and 86 of 96 return-pickup requests. Eighteen home-trial examples go to availability. For all eight garments in the “Nobody has brought…” template, the model predicts a refund inquiry. A production reviewer would want to distinguish a missing parcel from a missing payment before assigning either queue.

A smaller deployment also changes decisions. The [int8 ONNX export](results/onnx.json) gets 436 of 576 joint-change cases right under ONNX Runtime CPU, compared with 434 for the reference checkpoint. It agrees with the reference on only 530 of 576 cases. A two-example difference in aggregate accuracy hides 46 changed classifications. Compare predictions directly before replacing a model in a workflow.

## Limits and follow-up

Every test message belongs to one of six classes. The model has no way to decline unrelated requests. Class proportions are deliberately equal. All messages come from a common writing process, and some cases admit more than one reasonable interpretation. No independent annotator resolved them. The tests do not address multilingual messages, attachments, spelling variation or conversation history.

A useful next study would collect consented, de-identified examples from a later time window, assign labels independently, and group messages from the same conversation together. A separate development set could set a handoff threshold. Evaluation should then report the fraction of requests handled automatically alongside error rates on those requests and the rate at which unrelated requests are incorrectly accepted.

## Reproducibility

Run the [documented commands](README.md#reproduce) with Python 3.12 on CPU. The [model card](MODEL_CARD.md) records the base revision and file digests. The source prompts, deterministic expansion script, fitted final layer, predictions, and both inference formats accompany the report.
