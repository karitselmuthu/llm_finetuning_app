# llm_finetuning_app
[![Top language](https://img.shields.io/github/languages/top/karitselmuthu/llm_finetuning_app?style=flat-square)](https://github.com/karitselmuthu/llm_finetuning_app/languages)

QLoRA-first fine-tuning project. Local Mac is for `--smoke` sanity checks only;
real training runs on rented cloud GPUs (~$1-5/run for 7B QLoRA).

## Setup
```
pip install -r requirements.txt
```

## Layout
- `config/` — `base_config.yaml` + one yaml per method (`lora`, `qlora`)
- `data/dataset_builder.py` — loss masking, group-aware split, leak/dup filtering
- `models/` — model loading + one config-driven trainer (method = a flag, not a file)
- `eval/` — 3-leg eval harness: reference metrics, judge-vs-base, judge-vs-frontier (position-bias controlled)
- `scripts/` — `train.py`, `evaluate.py`, `merge_adapters.py`

## Order of work
Data quality → eval harness → hyperparameters. Don't tune hyperparameters
against a leaky dataset or a noisy judge — see each module's `demo()` for the
specific traps it guards against.

Every module with non-trivial logic runs standalone as a self-check:
```
python data/dataset_builder.py
python models/base_loader.py
python models/trainer.py
python eval/reference_metrics.py
python eval/llm_judge.py
python eval/providers.py
python utils/checkpoint_utils.py
```
