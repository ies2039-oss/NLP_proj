# Qwen3-8B Request classification experiment

Use Python 3.12 and a CUDA-enabled PyTorch installation. The training run used one RTX 4090 and BF16. Preserve the directory layout in this archive.

## Inputs

Place the local Hugging Face Qwen3-8B weights and tokenizer in `models/Qwen3-8B/`.
Place `request_pair_train_with_input.xlsx` and `request_pair_test_with_input.xlsx` in `request-labeling/`.
Each workbook needs `request_pair_id`, `input`, and `primary_code`. The input combines request and explanation.

## Run from the extracted archive root

```bash
pip install -r requirements.txt
python request-labeling/evaluate_requests.py prompt
python request-labeling/evaluate_requests.py lora
python request-labeling/report_requests.py
```

The Prompt run uses the included v1 prompt with greedy decoding and thinking disabled. The LoRA run uses a stratified development split with seed 42, a 100-epoch budget, and patience of five epochs based on development Macro-F1. It evaluates the best development checkpoint on the held-out test set.

Predictions and metrics are saved under `request-labeling/qwen_request_prompt/` and `request-labeling/qwen_request_lora/`. The LoRA directory contains `best_adapter/` and the training history. The report command exports the evaluation workbook and curves by epoch. Model weights and input workbooks are external inputs.
