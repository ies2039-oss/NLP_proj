"""Approach 3 — Qwen3-8B response prompt classification."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import torch
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets" / "response_dataset"
MODELS = HERE.parent / "models"
MODEL_NAMES = {"qwen": "Qwen3-8B"}
LEVELS = range(1, 6)
SEED = 42
DEVICE = "cuda"
PILOT_IDS_PATH = HERE / "pilot_response_ids.json"


@dataclass(frozen=True)
class Example:
    id: int
    text: str
    label: int


def read_excel(path):
    book = load_workbook(path, read_only=True)
    try:
        header, *data = book.active.values
        return [dict(zip(header, row, strict=True)) for row in data]
    finally:
        book.close()


def dataset(suffix):
    name = {"train80": "train", "test20": "test"}[suffix]
    rows = read_excel(DATA / f"response_gold_{name}.xlsx")
    data = [Example(row["response_id"], row["Response"], row["AI Code"]) for row in rows]
    assert len(data) == len({row.id for row in data})
    assert all(type(row.label) is int and row.label in LEVELS and row.text.strip() for row in data)
    return data


def pilot_ids():
    return set(json.loads(PILOT_IDS_PATH.read_text(encoding="utf-8")))


def score(gold, pred):
    assert len(gold) == len(pred) and len(gold)
    table = [[0] * 6 for _ in LEVELS]
    for target, prediction in zip(gold, pred, strict=True):
        table[target - 1][prediction - 1 if prediction is not None else 5] += 1
    entries = {}
    matched = 0
    for i, label in enumerate(LEVELS):
        tp = table[i][i]
        support = sum(table[i])
        predicted = sum(row[i] for row in table)
        entries[label] = {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
            "support": support,
        }
        matched += tp
    valid = [(a, b) for a, b in zip(gold, pred, strict=True) if b is not None]
    size = len(valid)
    mae = kappa = None
    if size:
        actual = Counter(a for a, _ in valid)
        predicted = Counter(b for _, b in valid)
        observed = sum((a - b) ** 2 for a, b in valid)
        expected = sum((a - b) ** 2 * actual[a] * predicted[b] for a in LEVELS for b in LEVELS) / size
        mae = sum(abs(a - b) for a, b in valid) / size
        kappa = 1 - observed / expected if expected else None
    return {
        "n": len(gold), "valid_n": size, "accuracy": matched / len(gold),
        "macro_f1": sum(x["f1"] for x in entries.values()) / 5,
        "valid_rate": size / len(gold), "mae_valid": mae, "qwk_valid": kappa,
        "per_class": entries, "confusion_true_1_to_5_pred_1_to_5_or_invalid": table,
    }


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def export_test(directory, test, predictions):
    assert set(predictions) == {row.id for row in test}
    with (directory / "predictions.jsonl").open("w") as out:
        for row in test:
            out.write(json.dumps({"response_id": row.id, "reference": row.label, **predictions[row.id]},
                                 ensure_ascii=False) + "\n")
    calibration = pilot_ids()
    subsets = {"main_nonpilot": [row for row in test if row.id not in calibration], "all_test": test}
    assert len(subsets["main_nonpilot"]) == 1102 and len(test) == 1117
    result = {key: score([row.label for row in subset], [predictions[row.id]["level"] for row in subset])
              for key, subset in subsets.items()}
    atomic_json(directory / "test_metrics.json", result)
    print({key: {k: v for k, v in values.items() if k not in ("per_class", "confusion_true_1_to_5_pred_1_to_5_or_invalid")}
           for key, values in result.items()}, flush=True)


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
    try:
        value = json.loads(raw.strip())
    except json.JSONDecodeError:
        return {"level": None, "reason": None, "status": "invalid_json", "raw_output": raw}
    if (not isinstance(value, dict) or set(value) != {"level", "reason"}
            or type(value["level"]) is not int or value["level"] not in LEVELS
            or not isinstance(value["reason"], str) or not value["reason"].strip()):
        return {"level": None, "reason": None, "status": "invalid_schema", "raw_output": raw}
    return {"level": value["level"], "reason": value["reason"], "status": "ok", "raw_output": raw}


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
            outputs[cached.pop("response_id")] = cached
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
                out.write(json.dumps({"response_id": ident, **result}, ensure_ascii=False) + "\n")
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
        assert "{{Response}}" in (HERE / "response_only_prompt_v4.3.txt").read_text(encoding="utf-8")
        assert len({e.id for e in test} - pilot_ids()) == 1102
        print(f"Test {len(test)}")
        return

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    directory = HERE / "qwen_response_prompt"
    directory.mkdir(exist_ok=True)
    run_prompt("qwen", directory, test, prompt_path=HERE / "response_only_prompt_v4.3.txt", placeholder="{{Response}}")


if __name__ == "__main__":
    main()
