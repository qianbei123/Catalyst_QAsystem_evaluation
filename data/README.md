# Data

Put your evaluation datasets here. Each file is either a JSON array or JSON Lines
(one JSON object per line). `eval.py` reads two fields per record: the question and the
ground truth (configurable with `--question-field` / `--answer-field`).

## Download

The evaluation dataset is hosted on Hugging Face:
<https://huggingface.co/datasets/muchengnanjiu/Catalyst_Database>

```bash
huggingface-cli download muchengnanjiu/Catalyst_Database --repo-type dataset --local-dir data
```

## Verify

```bash
uv run python eval.py --dataset data/<your-dataset>.jsonl --trigger "check"
```
