"""Run the response-only classification experiments with local model weights."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F
from openpyxl import load_workbook
from peft import (LoraConfig, PeftModel, TaskType, get_peft_model,
                  get_peft_model_state_dict, set_peft_model_state_dict)
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
MODELS = DATA.parent / "models"
BASENAME = "response_labeling_all_unique_codex_v4.3"
ATTACHMENTS = Path("/root/.codex/attachments/d3c9b0db-815e-4a91-bbef-8cd45f70f0d7")
MODEL_NAMES = {"llama": "Llama-2-7b-hf", "qwen": "Qwen3-8B"}
LEVELS = range(1, 6)
SEED = 42
MICRO_BATCH = 8
EFFECTIVE_BATCH = 32
TRAIN_EPOCHS = 3
EVAL_BUCKET = 4
DEVICE = "cuda"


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
    rows = read_excel(DATA / f"{BASENAME}_{suffix}.xlsx")
    data = [Example(row["response_id"], row["Response"], row["AI Code"]) for row in rows]
    assert len(data) == len({row.id for row in data})
    assert all(type(row.label) is int and row.label in LEVELS and row.text.strip() for row in data)
    return data


def development_split(data):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for example in data:
        groups[example.label].append(example)
    # Take exactly 447 rows, assigning rounding remainders to the largest fractions.
    count = round(len(data) / 10)
    quota = {label: len(groups[label]) // 10 for label in LEVELS}
    priority = sorted(LEVELS, key=lambda label: (-(len(groups[label]) % 10), label))
    for label in priority[:count - sum(quota.values())]:
        quota[label] += 1
    dev_ids = {example.id for label in LEVELS for example in rng.sample(groups[label], quota[label])}
    train = [example for example in data if example.id not in dev_ids]
    dev = [example for example in data if example.id in dev_ids]
    assert len(train) == 4020 and len(dev) == 447
    return train, dev


def pilot_ids():
    return {row["response_id"] for count in (50, 10)
            for row in read_excel(ATTACHMENTS / f"response_labeling_sample_additional_{count}.xlsx")}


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


def run_prompt(model_key, directory, test, *, prompt_path=None, placeholder="{{Response}}"):
    tokenizer, model = load_base(model_key)
    model.eval()
    prompt = (prompt_path or DATA / "response_only_prompt_v4.3.txt").read_text(encoding="utf-8")
    batch_size = {"llama": 8, "qwen": 16}[model_key]
    max_new_tokens = 96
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


def digit_ids(tokenizer):
    digits = [tokenizer.convert_tokens_to_ids(str(level)) for level in LEVELS]
    assert len(set(digits)) == 5 and tokenizer.unk_token_id not in digits
    assert [tokenizer.decode([token]).strip() for token in digits] == list(map(str, LEVELS))
    return torch.tensor(digits, device=DEVICE)


def encoded_examples(tokenizer, data, max_positions):
    encodings = tokenizer([row.text for row in data], add_special_tokens=True)["input_ids"]
    assert min(map(len, encodings)) > 0 and max(map(len, encodings)) <= max_positions
    return [(row, ids) for row, ids in zip(data, encodings, strict=True)]


def classify_batch(model, examples, pad, classes):
    rows, input_ids = zip(*examples, strict=True)
    inputs = collate(input_ids, pad)
    outputs = model(**inputs, use_cache=False, logits_to_keep=1)
    logits = outputs.logits[:, -1, :].index_select(-1, classes).float()
    labels = torch.tensor([row.label - 1 if row.label is not None else -100 for row in rows], dtype=torch.long, device=DEVICE)
    return logits, labels


def evaluate_classifier(model, examples, pad, classes):
    model.eval()
    gold = []
    predictions = {}
    loss = 0.0
    ordered = sorted(examples, key=lambda item: len(item[1]))
    with torch.inference_mode():
        for start in range(0, len(ordered), 16):
            batch = ordered[start:start + 16]
            logits, labels = classify_batch(model, batch, pad, classes)
            loss += F.cross_entropy(logits, labels, reduction="sum").item()
            for (row, _), prediction in zip(batch, logits.argmax(dim=-1).tolist(), strict=True):
                gold.append(row.label)
                predictions[row.id] = {"level": prediction + 1, "status": "ok"}
    result = score(gold, [entry["level"] for entry in predictions.values()])
    result["loss"] = loss / len(examples)
    return result, predictions


def training_batches(examples, epoch):
    rng = random.Random(SEED + epoch)
    entries = sorted(examples, key=lambda item: len(item[1]))
    # Shuffle narrow length buckets, then shuffle optimizer groups across buckets.
    groups = []
    for start in range(0, len(entries), EFFECTIVE_BATCH * EVAL_BUCKET):
        bucket = entries[start:start + EFFECTIVE_BATCH * EVAL_BUCKET]
        rng.shuffle(bucket)
        groups.extend(bucket[i:i + EFFECTIVE_BATCH] for i in range(0, len(bucket), EFFECTIVE_BATCH))
    rng.shuffle(groups)
    return groups


def run_lora(model_key, directory, test, epochs, min_epochs, *, patience=2, f1_only_patience=False):
    train, dev = development_split(dataset("train80"))
    assert not ({row.id for row in train + dev} & {row.id for row in test})
    split = {"train": [row.id for row in train], "dev": [row.id for row in dev]}
    atomic_json(directory / "split_ids.json", split)
    tokenizer, base = load_base(model_key)
    classes = digit_ids(tokenizer)
    pad = tokenizer.pad_token_id
    positions = base.config.max_position_embeddings
    checkpoint = directory / "best_adapter"
    completion = directory / "train_summary.json"
    if completion.is_file():
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False)
    else:
        train_encoded = encoded_examples(tokenizer, train, positions)
        dev_encoded = encoded_examples(tokenizer, dev, positions)
        model = get_peft_model(base, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
        ))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.print_trainable_parameters()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=2e-4)
        step, stale, last_epoch = 0, 0, -1
        best = (-math.inf, -math.inf)
        best_state = None
        train_history, dev_history = [], []
        history_path = directory / "history.json"
        state_path = directory / "latest_state.pt"
        run_config = {"model": model_key, "epochs": epochs, "min_epochs": min_epochs, "split": split}
        seconds_before_resume = 0.0
        peak_before_resume = 0.0
        if state_path.is_file():
            saved = torch.load(state_path, map_location="cpu", weights_only=True)
            previous_config = saved["run_config"]
            if (previous_config["model"] != model_key or previous_config["split"] != split
                    or previous_config["epochs"] > epochs):
                raise ValueError("Resume configuration differs from saved training state.")
            set_peft_model_state_dict(model, saved["adapter"])
            optimizer.load_state_dict(saved["optimizer"])
            last_epoch, step, stale, best = (saved[key] for key in ("epoch", "step", "stale", "best"))
            best_state = saved["best_adapter"]
            train_history, dev_history = saved["history"]["train"], saved["history"]["dev"]
            if f1_only_patience:
                highest = max(point["macro_f1"] for point in dev_history)
                stale = len(dev_history) - 1 - next(
                    i for i, point in enumerate(dev_history) if point["macro_f1"] == highest
                )
            seconds_before_resume = saved["seconds"]
            peak_before_resume = saved["peak_gib"]
            del saved
            print(f"Resumed {model_key} after epoch {last_epoch}, step {step}", flush=True)
        start_time = perf_counter()

        def runtime():
            return seconds_before_resume + perf_counter() - start_time

        def peak_memory():
            return max(peak_before_resume, torch.cuda.max_memory_allocated() / 2**30)

        def dev_check(epoch):
            nonlocal best, stale, best_state
            metrics, _ = evaluate_classifier(model, dev_encoded, pad, classes)
            dev_history.append({"step": step, "epoch": epoch, **metrics})
            rank = (metrics["macro_f1"], -metrics["loss"])
            adapter = {name: value.detach().cpu().clone()
                       for name, value in get_peft_model_state_dict(model).items()}
            improved = metrics["macro_f1"] > best[0] if f1_only_patience else rank > best
            stale = 0 if improved else stale + 1
            if rank > best:
                best = rank
                best_state = adapter
                model.save_pretrained(checkpoint)
            history = {"train": train_history, "dev": dev_history}
            temporary = state_path.with_suffix(".tmp")
            torch.save({"run_config": run_config, "epoch": epoch, "step": step, "stale": stale,
                        "best": best, "seconds": runtime(), "peak_gib": peak_memory(),
                        "adapter": adapter, "best_adapter": best_state,
                        "history": history, "optimizer": optimizer.state_dict()}, temporary)
            temporary.replace(state_path)
            atomic_json(history_path, history)
            print(f"Dev {model_key} epoch={epoch}/{epochs} step={step} loss={metrics['loss']:.4f} "
                  f"macro_f1={metrics['macro_f1']:.4f} accuracy={metrics['accuracy']:.4f} "
                  f"elapsed={runtime():.1f}s", flush=True)

        if last_epoch < 0:
            dev_check(0)
        for epoch in range(max(1, last_epoch + 1), epochs + 1):
            if stale >= patience and epoch - 1 >= min_epochs:
                break
            model.train()
            examples_seen, rolling_loss = 0, 0.0
            groups = training_batches(train_encoded, epoch)
            for batch_index, group in enumerate(groups, 1):
                optimizer.zero_grad(set_to_none=True)
                group_loss = torch.zeros((), device=DEVICE)
                for offset in range(0, len(group), MICRO_BATCH):
                    micro = group[offset:offset + MICRO_BATCH]
                    logits, labels = classify_batch(model, micro, pad, classes)
                    loss = F.cross_entropy(logits, labels, reduction="sum") / len(group)
                    loss.backward()
                    group_loss += loss.detach()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                step += 1
                batch_loss = group_loss.item()
                train_history.append({"step": step, "epoch": epoch, "loss": batch_loss})
                examples_seen += len(group)
                rolling_loss += batch_loss * len(group)
                if batch_index % 40 == 0 or batch_index == len(groups):
                    print(f"Train {model_key} epoch={epoch}/{epochs} step={step} "
                          f"loss={rolling_loss/examples_seen:.4f} elapsed={runtime():.1f}s", flush=True)
            dev_check(epoch)
        chosen = max(dev_history, key=lambda x: (x["macro_f1"], -x["loss"]))
        assert dev_history[-1]["epoch"] >= min_epochs
        set_peft_model_state_dict(model, best_state)
        model.save_pretrained(checkpoint)
        atomic_json(completion, {"best_step": chosen["step"], "best_epoch": chosen["epoch"],
                                "epochs_run": dev_history[-1]["epoch"], "early_stop": dev_history[-1]["epoch"] < epochs,
                                "train_seconds": runtime(), "peak_allocated_gib": peak_memory()})
        del optimizer
    test_encoded = encoded_examples(tokenizer, test, positions)
    _, predictions = evaluate_classifier(model, test_encoded, pad, classes)
    export_test(directory, test, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["prompt", "lora"])
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--min-epochs", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.min_epochs <= args.epochs:
        parser.error("require 0 <= min-epochs <= epochs and positive epochs")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    suffix = f"_{args.epochs}ep" if args.task == "lora" and args.epochs != TRAIN_EPOCHS else ""
    directory = HERE / f"{args.model}_{args.task}{suffix}"
    directory.mkdir(exist_ok=True)
    test = dataset("test20")
    if args.task == "prompt":
        run_prompt(args.model, directory, test)
    else:
        run_lora(args.model, directory, test, args.epochs, args.min_epochs)


if __name__ == "__main__":
    main()
