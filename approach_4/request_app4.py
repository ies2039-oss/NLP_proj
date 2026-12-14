"""Approach 4 — Qwen3-8B request LoRA fine-tuning and evaluation."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets" / "request_dataset"
MODELS = HERE.parent / "models"
MODEL_NAMES = {"qwen": "Qwen3-8B"}
LEVELS = range(1, 14)
SEED = 42
DEVICE = "cuda"
UNCLEAR = "Unclear / Insufficient Information"
MICRO_BATCH = 8
EFFECTIVE_BATCH = 32
EVAL_BUCKET = 4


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


def development_split(data):
    groups = defaultdict(list)
    for example in data:
        if example.label is not None:
            groups[example.label].append(example)
    rng = random.Random(SEED)
    val_ids = {e.id for group in groups.values() for e in rng.sample(group, round(len(group) / 10))}
    return ([e for e in data if e.label is not None and e.id not in val_ids],
            [e for e in data if e.id in val_ids])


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


def digit_ids(tokenizer):
    # Single-token internal class symbols, decoded back to integer codes by argmax.
    symbols = list("ABCDEFGHIJKLM")
    ids = [tokenizer.encode(symbol, add_special_tokens=False) for symbol in symbols]
    assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == len(symbols)
    return torch.tensor([x[0] for x in ids], device=DEVICE)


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
    from peft import (LoraConfig, PeftModel, TaskType, get_peft_model,
                      get_peft_model_state_dict, set_peft_model_state_dict)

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
    parser.add_argument("--check-data", action="store_true", help="Validate inputs without loading Qwen.")
    args = parser.parse_args()
    test = dataset("test20")
    if args.check_data:
        train, dev = development_split(dataset("train80"))
        assert not ({e.id for e in train + dev} & {e.id for e in test})
        print(f"Train {len(train)}, development {len(dev)}")
        print(f"Test {len(test)}")
        return

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    directory = HERE / "qwen_request_lora"
    directory.mkdir(exist_ok=True)
    run_lora("qwen", directory, test, epochs=100, min_epochs=1, patience=5, f1_only_patience=True)


if __name__ == "__main__":
    main()
