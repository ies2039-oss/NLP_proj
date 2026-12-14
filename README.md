# NYC community board budget requests and agency responses

This project compares four ways to classify NYC community board budget requests and the agencies’ written responses. The **request** task identifies the action a board asks for. The **response** task estimates how strongly an agency supports the request.

## Codebooks and Approach 3 prompts

| Task | Codebooks | Prompt text used by Qwen3-8B |
| --- | --- | --- |
| Request action | [v2, cited in the prompt](request_codebook_v2.pdf) and [v3, pilot calibration](request_codebook.pdf) | [Full v1 Classification Prompt](approach_3/request_action_prompt_v1.txt) |
| Agency response | [Response Responsiveness Codebook v1.0](response_codebook.pdf) | [Appendix A. Full Response-Only Prompt (v4.3)](approach_3/response_only_prompt_v4.3.txt) |

The request prompt takes the combined request and explanation at `{{input}}`. The response prompt takes only the agency reply at `{{Response}}`.

## Explore the results

Each approach folder contains the code and two Excel workbooks. Open a workbook and compare the prediction in `y^` with the reference label. The saved results can be reviewed without running the models.

| Approach | Request predictions | Response predictions | What to look for |
| --- | --- | --- | --- |
| [1. Dictionary and regex rules](approach_1/) | [Requests](approach_1/request_app1_test_result.xlsx) | [Responses](approach_1/response_app1_test_result.xlsx) | Rules can return `Unclear / Insufficient Information` for requests or `Abstain` for responses. |
| [2. Logistic regression](approach_2/) | [Requests](approach_2/request_app2_test_result.xlsx) | [Responses](approach_2/response_app2_test_result.xlsx) | Separate sheets compare unigram counts, bigram counts and TF-IDF. |
| [3. Qwen3-8B prompting](approach_3/) | [Requests](approach_3/request_app3_test_result.xlsx) | [Responses](approach_3/response_app3_test_result.xlsx) | The request prompt uses v1 and the response prompt uses v4.3. |
| [4. Qwen3-8B LoRA fine-tuning](approach_4/) | [Requests](approach_4/request_app4_test_result.xlsx) | [Responses](approach_4/response_app4_test_result.xlsx) | Development macro F1 determined checkpoint selection. The response run selected epoch 27. |

## Data and evaluation

| Dataset | Input columns | Reference label | Training rows | Test rows |
| --- | --- | --- | ---: | ---: |
| [Request pairs](datasets/request_dataset/) | `Request`, `Explanation` | `primary_code` (01–13) | 13,694 | 3,423 |
| [Unique responses](datasets/response_dataset/) | `Response` | `AI Code` (1–5) | 4,467 | 1,117 |

**Requests.** Match rows across workbooks by `request_pair_id`. The 13-class evaluation excludes 14 test rows with unclear reference labels, leaving 3,409 scored rows. The workbooks retain all test rows. Treat codes such as `04` and `4` as the same class.

**Responses.** Match rows by `response_id`. The reference codes are AI-generated, so the scores measure agreement with those labels. The rules and logistic regression notebooks evaluate all 1,117 responses. The primary Qwen evaluation excludes 15 pilot responses. For a direct comparison across all four approaches, use the same 1,102 IDs marked `Included in Primary Test` in the Qwen workbooks.

## Code and dependencies

Approaches 1 and 2 each have a request notebook and a response notebook. They use Jupyter, pandas, openpyxl, NumPy, SciPy and scikit-learn. Open them from the project root or their approach folder. Running the final export cell replaces the corresponding results workbook.

The Python scripts in [Approach 3](approach_3/README.md) and [Approach 4](approach_4/README.md) document the Qwen experiments. Each folder includes a requirements file and the pilot response IDs. Approach 3 also includes the prompt templates. The original runs used Python 3.12, CUDA and local Qwen3-8B weights. Model weights and training checkpoints are outside this repository.
