# Approach 4 — Qwen3-8B LoRA

The two Python files document the LoRA runs in the adjacent test workbooks. Each workbook stores the original model prediction in `y^`.

- `request_app4.py` combines `Request` and `Explanation` and predicts one of 13 action codes. The split excludes unclear training labels and contains 12,273 training and 1,365 development examples. The run allowed up to 100 epochs with five epochs of patience on development macro F1.
- `response_app4.py` predicts a level from 1 to 5 using `Response`. The split contains 4,020 training and 447 development examples. The 100-epoch run selected epoch 27 using development macro F1. The primary evaluation excludes 15 pilot records from the 1,117 test responses.
- `report_requests.py` compares saved request predictions and metrics from both approaches and plots the LoRA learning curves. It requires the original JSON logs and training history.

The scripts separate the LoRA branch from the original combined evaluators and read the project’s gold files in `../datasets/`. Both splits use seed 42. The original runs used Python 3.12, CUDA and local weights at `../models/Qwen3-8B/`. The workbooks contain previously saved results.
