# Approach 3 — Qwen3-8B prompting

The two Python files document the prompt runs in the adjacent test workbooks. Each workbook stores the original model prediction in `y^`.

- `request_app3.py` combines `Request` and `Explanation` and applies `request_action_prompt_v1.txt`. The evaluator scores the 13 action codes and skips unclear reference labels.
- `response_app3.py` applies `response_only_prompt_v4.3.txt` to `Response` and compares the predicted level with `AI Code`. The primary evaluation excludes the 15 test IDs listed among the pilot records in `pilot_response_ids.json`, leaving 1,102 responses.

Both runs used greedy decoding with thinking disabled. The scripts separate the prompt branch from the original combined evaluators and read the project’s gold files in `../datasets/`. The original runs used Python 3.12, CUDA and local weights at `../models/Qwen3-8B/`. The workbooks contain previously saved results.
