"""Run Qwen3 request-action Prompt and LoRA experiments."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "response-labeling" / "model_evaluation"))
import evaluate as shared

LEVELS = range(1, 14)
UNCLEAR = "Unclear / Insufficient Information"


def dataset(split):
    name = {"train80": "train", "test20": "test"}[split]
    rows = shared.read_excel(HERE / f"request_pair_{name}_with_input.xlsx")
    examples = [
        shared.Example(row["request_pair_id"], row["input"],
                       None if row["primary_code"] == UNCLEAR else int(row["primary_code"]))
        for row in rows
    ]
    assert len({row.id for row in examples}) == len(examples)
    assert all(row.label is None or row.label in LEVELS for row in examples)
    return examples


def split(data):
    groups = defaultdict(list)
    for example in data:
        if example.label is not None:
            groups[example.label].append(example)
    rng = random.Random(shared.SEED)
    val_ids = {e.id for group in groups.values() for e in rng.sample(group, round(len(group) / 10))}
    return ([e for e in data if e.label is not None and e.id not in val_ids],
            [e for e in data if e.id in val_ids])


def code_tokens(tokenizer):
    # Single-token internal class symbols, decoded back to integer codes by argmax.
    symbols = list("ABCDEFGHIJKLM")
    ids = [tokenizer.encode(symbol, add_special_tokens=False) for symbol in symbols]
    assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == len(symbols)
    return torch.tensor([x[0] for x in ids], device=shared.DEVICE)


def parse(raw):
    result = {"level": None, "raw_output": raw}
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        return {**result, "status": "invalid_json"}
    if (not isinstance(obj, dict) or set(obj) != {"primary_code", "reason", "input_conflict"}
            or not isinstance(obj["reason"], str) or not obj["reason"].strip()
            or type(obj["input_conflict"]) is not bool):
        return {**result, "status": "invalid_schema"}
    code = obj["primary_code"]
    if code is not None and (type(code) is not int or code not in LEVELS):
        return {**result, "status": "invalid_schema"}
    return {**result, "level": code, "status": "unclear" if code is None else "ok",
            "reason": obj["reason"], "input_conflict": obj["input_conflict"]}


def score(gold, pred):
    matrix = [[0] * 14 for _ in LEVELS]
    for a, b in zip(gold, pred, strict=True):
        if a is None:
            continue
        matrix[a - 1][b - 1 if b is not None else 13] += 1
    n = sum(map(sum, matrix))
    assert n
    classes = {}
    for i, label in enumerate(LEVELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        classes[label] = {"support": support, "precision": tp / predicted if predicted else 0,
                          "recall": tp / support if support else 0,
                          "f1": 2 * tp / (support + predicted) if support + predicted else 0}
    return {"n": n, "accuracy": sum(matrix[i][i] for i in range(13)) / n,
            "macro_f1": sum(row["f1"] for row in classes.values()) / 13,
            "per_class": classes, "confusion": matrix}


def export(directory, data, predictions):
    assert set(predictions) == {e.id for e in data}
    rows = [{"request_pair_id": e.id, "reference": e.label, **predictions[e.id]} for e in data]
    path = directory / "predictions.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    result = score([row["reference"] for row in rows], [row["level"] for row in rows])
    result.update(total=len(rows), unclear_reference=sum(r["reference"] is None for r in rows),
                  unclear_correct=sum(r["reference"] is None and r["status"] == "unclear" for r in rows),
                  invalid_outputs=sum(r["status"].startswith("invalid") for r in rows),
                  unclear_outputs=sum(r["status"] == "unclear" for r in rows))
    shared.atomic_json(directory / "test_metrics.json", result)
    print({k:v for k,v in result.items() if k not in ("per_class","confusion")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["prompt", "lora"])
    args = parser.parse_args()
    shared.dataset = dataset
    shared.development_split = split
    shared.digit_ids = code_tokens
    shared.parse_prediction = parse
    shared.score = score
    shared.export_test = export
    torch.manual_seed(shared.SEED)
    torch.cuda.manual_seed_all(shared.SEED)
    directory = HERE / f"qwen_request_{args.task}"
    directory.mkdir(exist_ok=True)
    test = dataset("test20")
    train, dev = split(dataset("train80"))
    print(f"train={len(train)} dev={len(dev)} test={len(test)}", flush=True)
    if args.task == "prompt":
        shared.run_prompt("qwen", directory, test, prompt_path=HERE / "request_action_prompt_v1.txt",
                          placeholder="{{input}}")
    else:
        shared.run_lora("qwen", directory, test, epochs=100, min_epochs=1, patience=5, f1_only_patience=True)


if __name__ == "__main__":
    main()
