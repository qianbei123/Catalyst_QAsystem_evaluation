# Catalyst QA System Evaluation

An evaluation suite for catalyst question answering.

The project combines two independent pieces:

- **Cat-Agent** — a retrieval-augmented QA system that answers catalyst questions by
  combining structured reaction knowledge with scientific literature, then verifies the
  result before returning it.
- **Evaluator** — a lightweight, reusable evaluation framework for running datasets through
  answerers and judges, with concurrency, resumable runs, and structured result records.

The evaluator is framework-agnostic and can be used on its own. Cat-Agent is the reference
system it was built to evaluate.

## Dataset

The evaluation dataset is hosted on Hugging Face:

<https://huggingface.co/datasets/muchengnanjiu/Catalyst_Database>

## Quick start

Requires Python 3.12.

```bash
uv sync
uv run python eval.py --dataset <path-to-dataset> --trigger "manual"
```

Running Cat-Agent additionally requires model and retrieval endpoints; the expected
configuration is described in `config/config.example.toml`.

## Repository

<https://github.com/qianbei123/Catalyst_QAsystem_evaluation>
