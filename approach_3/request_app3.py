"""Approach 3 — Qwen3-8B request prompt classification."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import torch
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets" / "request_dataset"
MODELS = HERE.parent / "models"
MODEL_NAMES = {"qwen": "Qwen3-8B"}
LEVELS = range(1, 14)
SEED = 42
DEVICE = "cuda"
UNCLEAR = "Unclear / Insufficient Information"


@dataclass(frozen=True)
class Example:
    id: int
    text: str
    label: int | None


def read_excel(path):
    book = load_workbook(path, read_only=True)
    try:
        header, *data = book.active.values
        return [dict(zip(header, row, strict=True)) for row in data]
    finally:
        book.close()


def dataset(split):
    name = {"train80": "train", "test20": "test"}[split]
    rows = read_excel(DATA / f"request_gold_{name}.xlsx")
    examples = [
        Example(row["request_pair_id"], f"request: {row['Request'] or ''}\nexplanation: {row['Explanation'] or ''}",
                       None if row["primary_code"] == UNCLEAR else int(row["primary_code"]))
        for row in rows
    ]
    assert len({row.id for row in examples}) == len(examples)
    assert all(row.label is None or row.label in LEVELS for row in examples)
    return examples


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


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def export_test(directory, data, predictions):
    assert set(predictions) == {e.id for e in data}
    rows = [{"request_pair_id": e.id, "reference": e.label, **predictions[e.id]} for e in data]
    path = directory / "predictions.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    result = score([row["reference"] for row in rows], [row["level"] for row in rows])
    result.update(total=len(rows), unclear_reference=sum(r["reference"] is None for r in rows),
                  unclear_correct=sum(r["reference"] is None and r["status"] == "unclear" for r in rows),
                  invalid_outputs=sum(r["status"].startswith("invalid") for r in rows),
                  unclear_outputs=sum(r["status"] == "unclear" for r in rows))
    atomic_json(directory / "test_metrics.json", result)
    print({k:v for k,v in result.items() if k not in ("per_class","confusion")}, flush=True)


def load_base(model_key):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = MODELS / MODEL_NAMES[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
    )
    return tokenizer, model


def collate(items, pad):
    length = max(map(len, items))
    input_ids = torch.full((len(items), length), pad, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, ids in enumerate(items):
        input_ids[index, -len(ids):] = torch.tensor(ids)
        attention_mask[index, -len(ids):] = 1
    return {"input_ids": input_ids.to(DEVICE), "attention_mask": attention_mask.to(DEVICE)}


def parse_prediction(raw):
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


def run_prompt(model_key, directory, test, *, prompt_path, placeholder):
    tokenizer, model = load_base(model_key)
    model.eval()
    prompt = prompt_path.read_text(encoding="utf-8")
    batch_size = {"llama": 8, "qwen": 16}[model_key]
    max_new_tokens = 96
    from transformers import GenerationConfig

    config = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id,
    )
    inputs = {}
    for row in test:
        text = prompt.replace(placeholder, row.text)
        if model_key == "qwen":
            ids = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                                tokenize=True, add_generation_prompt=True, enable_thinking=False)
        else:
            ids = tokenizer.encode(text, add_special_tokens=True)
        inputs[row.id] = ids
    max_input = max(map(len, inputs.values()))
    assert max_input + max_new_tokens <= model.config.max_position_embeddings
    print(f"Prompt token lengths: max {max_input}; max output {max_new_tokens}", flush=True)

    cache = directory / "progress.jsonl"
    outputs = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            cached = json.loads(line)
            outputs[cached.pop("request_pair_id")] = cached
    ordered = sorted((row.id for row in test if row.id not in outputs), key=lambda ident: len(inputs[ident]))
    start = perf_counter()
    def generate(ids):
        encoded = collate([inputs[ident] for ident in ids], tokenizer.pad_token_id)
        try:
            sequences = model.generate(**encoded, generation_config=config, use_model_defaults=False, do_sample=False)
        except torch.cuda.OutOfMemoryError:
            if len(ids) == 1:
                raise
        else:
            new_tokens = sequences[:, encoded["input_ids"].shape[1]:]
            return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        del encoded
        torch.cuda.empty_cache()
        middle = len(ids) // 2
        print(f"Retrying generation in smaller batches ({middle} + {len(ids)-middle})", flush=True)
        return generate(ids[:middle]) + generate(ids[middle:])

    with cache.open("a") as out, torch.inference_mode():
        for start_index in range(0, len(ordered), batch_size):
            ids = ordered[start_index:start_index + batch_size]
            for ident, text in zip(ids, generate(ids), strict=True):
                result = parse_prediction(text)
                outputs[ident] = result
                out.write(json.dumps({"request_pair_id": ident, **result}, ensure_ascii=False) + "\n")
            out.flush()
            if start_index % (batch_size * 10) == 0 or len(outputs) == len(test):
                print(f"Prompt {model_key}: {len(outputs)}/{len(test)} rows, {perf_counter()-start:.1f}s", flush=True)
    export_test(directory, test, outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="Validate inputs without loading Qwen.")
    args = parser.parse_args()
    test = dataset("test20")
    if args.check_data:
        assert "{{input}}" in (HERE / "request_action_prompt_v1.txt").read_text(encoding="utf-8")
        print(f"Test {len(test)}")
        return

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    directory = HERE / "qwen_request_prompt"
    directory.mkdir(exist_ok=True)
    run_prompt("qwen", directory, test, prompt_path=HERE / "request_action_prompt_v1.txt", placeholder="{{input}}")


if __name__ == "__main__":
    main()
