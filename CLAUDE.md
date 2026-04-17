# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is Kronos

Kronos is a decoder-only foundation model pre-trained on financial K-line (candlestick) data from 45+ global exchanges. It uses a two-stage framework:
1. **KronosTokenizer** — encodes OHLCV K-line sequences into hierarchical discrete tokens via Binary Spherical Quantization (BSQ).
2. **Kronos** — an autoregressive Transformer pre-trained on those tokens for unified forecasting across quantitative tasks.

Models and tokenizers are hosted on Hugging Face (`NeoQuasar/Kronos-*`) and loaded via `PyTorchModelHubMixin`.

## Commands

### Install dependencies
```shell
pip install -r requirements.txt
# For finetuning with Qlib:
pip install pyqlib
```

### Run all tests
```shell
pytest tests/
```

### Run a single test
```shell
pytest tests/test_kronos_regression.py::test_kronos_predictor_regression
pytest tests/test_kronos_regression.py::test_kronos_predictor_mse
```

### Run prediction examples
```shell
python examples/prediction_example.py
python examples/prediction_wo_vol_example.py
python examples/prediction_batch_example.py
```

### Finetuning pipeline (multi-GPU)
```shell
python finetune/qlib_data_preprocess.py
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_tokenizer.py
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_predictor.py
python finetune/qlib_test.py --device cuda:0
```

## Architecture

### `model/`
- **`module.py`** — low-level building blocks: `BinarySphericalQuantizer` (BSQ), `BSQuantizer` wrapper, `TransformerBlock`, and supporting loss functions.
- **`kronos.py`** — three public classes:
  - `KronosTokenizer` — Transformer encoder → BSQ → Transformer decoder. Has `encode()`, `decode()`, and `indices_to_bits()` methods.
  - `Kronos` — autoregressive Transformer that takes token indices and temporal embeddings as input.
  - `KronosPredictor` — high-level wrapper that handles normalization, tokenization, autoregressive generation, and inverse normalization. Key methods: `predict()` (single series) and `predict_batch()` (parallel multi-series).
- **`__init__.py`** — exports `KronosTokenizer`, `Kronos`, `KronosPredictor` and a `get_model_class()` registry.

### `finetune/`
Domain-adaptation pipeline for the Chinese A-share market (Qlib-based). All paths and hyperparameters are centralized in **`finetune/config.py`** — edit this file before running any finetune script. Key paths to configure: `qlib_data_path`, `dataset_path`, `save_path`, `pretrained_tokenizer_path`, `pretrained_predictor_path`.

### `tests/`
Regression tests using `pytest`. They download model weights from HF Hub at specific revisions and compare outputs against stored CSVs in `tests/data/`. Tests run on CPU and require network access.

## Key Data Contract

`KronosPredictor.predict()` requires:
- `df`: DataFrame with columns `['open', 'high', 'low', 'close']` (plus optional `volume`, `amount`)
- `x_timestamp`: Series of historical timestamps
- `y_timestamp`: Series of future timestamps to predict

Input length should not exceed `max_context` (512 for base/small models, 2048 for mini).

## Gotchas

- **Silent truncation**: exceeding `max_context` silently truncates input — no error is raised.
- **`predict_batch()` requires uniform shapes**: all series must have identical historical length and `pred_len`; mismatches fail silently.
- **`volume`/`amount` affect tokenization quality**: they default to zeros if omitted, but including them produces better tokens.
- **Backtest outputs are raw signals**: no risk-factor neutralization or portfolio optimization is applied — not suitable for production without further processing.
- **`finetune/` comments are AI-generated**: treat the code itself as authoritative, not the docstrings/comments.
