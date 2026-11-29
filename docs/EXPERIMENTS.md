# Evaluation and reproducibility

## Question classification

The term project treats Korean campus questions as a five-class intent-routing problem. Character n-grams capture spelling and phrasing fragments. Paraphrases with little lexical overlap motivate the optional semantic correction, and domain rules handle cases where questions share vocabulary across categories. The semantic index stores example-question embeddings for classification. Answer evidence is retrieved by the category tools. [Classifier](../src/classifier.py#L850-L875) · [Semantic classifier](../src/semantic_classifier.py#L302-L374) · [Tool router](../src/tool_router.py#L80-L162)

The expected local files have distinct roles.

| Split | Input | Purpose |
| --- | --- | --- |
| Training | `data/train.json` | Fit the TF-IDF classifier and optionally build the semantic index |
| Validation | `data/valid.json` | Inspect labeled predictions while developing the classifier |
| Internal test | `data/test.json` | Evaluate labeled predictions after training |
| Submission | `data/test_cls.json` | Produce Task 1 predictions in the assignment format |

The [historical presentation](../PRESENTATION_MATERIAL.md#22-데이터-구성) describes the original split sizes and augmentation. The [augmentation script](../scripts/augment_classifier_data.py) can generate variants with shared label-specific generators across splits and checks for exact-string overlaps. Related variants can still share a template across splits. The underlying datasets and fitted artifacts are local, so the historical split and scores cannot be independently reproduced from this checkout.

With the authorized local data and the [runtime setup](../README.md#quick-start), run the classifier training and labeled evaluation from the repository root. The training script calls a normalizer that rewrites existing input JSON files in place and expects `model/label_mapping.json` for labeled inputs. Use a working copy of the data.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
bash ./train_classifier.sh
```

The launcher fits TF-IDF and writes `model/classifier_report.json` and, with usable validation rows, `outputs/valid_pred.json`. Use a fresh working copy without a saved semantic index to rebuild it as part of training. With `data/test.json`, the script writes `outputs/test_eval_output.json` plus `outputs/test_eval_output_errors.json` when usable gold labels are present. The labeled test CLI prints accuracy and macro F1. The training report also records the validation confusion matrix. The Task 1 submission flags omit gold labels and metrics. [Training launcher](../train_classifier.sh) · [Normalizer](../src/normalize_data.py) · [Metrics](../src/classifier.py#L776-L809) · [Prediction CLI](../src/classifier.py#L1041-L1099)

## Baselines and ablations

A reproducible comparison would group questions by template family before splitting and reserve independently collected questions for a final test. Evaluate a majority-label baseline and the keyword path, then compare TF-IDF alone, TF-IDF with semantic correction, TF-IDF with rules, and the full system on the same held-out questions. Record the dataset revision, split manifest, dependency versions, model and semantic-index identifiers, thresholds and enabled rules. Report per-label support, accuracy, macro F1 and the confusion matrix. When fitting both models from scratch, validation runs before the semantic index is built. Run a separate labeled evaluation with the intended index to measure the full pipeline. [Training order](../src/classifier.py#L896-L962)

The repository provides the evaluation code and operational fallback paths. Controlled ablation results and reproducible classifier scores are unavailable in the public checkout.

## Answer generation and verification

- **Offline checks.** The public [CI workflow](../.github/workflows/ci.yml) compiles Python sources and runs [pytest](../tests/). The tests cover the agent wrapper, labels, configuration, date parsing and URL checks. These checks use neither public APIs nor the GGUF weights.
- **Historical QA.** The [QA plan](../QA_VALIDATION_PLAN.md) describes representative questions and inspections performed in dry-run mode. That path bypasses real GGUF generation. The public checkout does not include the historical output artifacts.
- **Model and live sources.** To evaluate end-to-end answers, record the GGUF artifact revision, backend configuration, query time and source or snapshot timestamps. Score fact and source agreement, abstention when evidence is missing, and latency. Evaluate live lookups and replayed evidence separately. The historical dry run supplies no measurements for these conditions.
