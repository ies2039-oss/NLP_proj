"""Export Qwen3 request evaluation metrics, predictions, and learning curves."""
import json
from collections import defaultdict
from statistics import mean
from pathlib import Path
from openpyxl import Workbook, load_workbook
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
paths = [base.parent / "approach_3" / "qwen_request_prompt", base / "qwen_request_lora"]
metrics = [json.loads((p / "test_metrics.json").read_text()) for p in paths]
rows = [[json.loads(line) for line in (p / "predictions.jsonl").read_text().splitlines()] for p in paths]
history = json.loads((paths[1] / "history.json").read_text())
summary = json.loads((paths[1] / "train_summary.json").read_text())
assert len(rows[0]) == len(rows[1]) == 3423 and 1 <= summary["epochs_run"] <= 100
work = Workbook()
sheet = work.active
sheet.title = "Metrics"
fields = ("total", "n", "macro_f1", "accuracy", "invalid_outputs", "unclear_reference", "unclear_outputs", "unclear_correct")
sheet.append(["method", *fields])
classes = work.create_sheet("Per class")
classes.append(["method", "code", "support", "precision", "recall", "f1"])
for name, result in zip(("Prompt", "LoRA"), metrics, strict=True):
    sheet.append([name, *(result[key] for key in fields)])
    for level, scores in result["per_class"].items():
        classes.append([name, int(level), *(scores[key] for key in ("support","precision","recall","f1"))])
pred = work.create_sheet("Predictions")
pred.append(["request_pair_id","reference","prompt_prediction","prompt_status","prompt_reason","lora_prediction"])
for p,l in zip(*rows, strict=True):
    assert p["request_pair_id"] == l["request_pair_id"] and p["reference"] == l["reference"]
    pred.append([p["request_pair_id"],p["reference"],p["level"],p["status"],p.get("reason"),l["level"]])
    if pred.cell(pred.max_row,5).data_type == "f":
        pred.cell(pred.max_row,5).data_type = "s"
for tab in work:
    tab.freeze_panes = "A2"
    tab.auto_filter.ref = tab.dimensions
work.save(base / "qwen_request_evaluation.xlsx")
assert load_workbook(base / "qwen_request_evaluation.xlsx", read_only=True)["Predictions"].max_row == 3424
fig, axes = plt.subplots(2,1,figsize=(8,6),layout="constrained",sharex=True)
train,dev = history["train"],history["dev"]
train_by_epoch = defaultdict(list)
for point in train:
    train_by_epoch[point["epoch"]].append(point["loss"])
epochs = sorted(train_by_epoch)
axes[0].plot(epochs, [mean(train_by_epoch[e]) for e in epochs], "o-", label="Train epoch mean")
axes[0].plot([x["epoch"] for x in dev], [x["loss"] for x in dev], "o-", label="Development")
axes[0].set(ylabel="13-class cross-entropy", title="Qwen3-8B LoRA | NYC request classification")
axes[0].legend()
axes[1].plot([x["epoch"] for x in dev], [x["macro_f1"] for x in dev], "o-")
axes[1].set(ylabel="Development Macro-F1", xlabel="Epoch", ylim=(0, 1))
ticks = sorted(set(range(0, epochs[-1] + 1, 2)) | {summary["best_epoch"], epochs[-1]})
axes[1].set_xticks(ticks)
for axis in axes:
    axis.axvline(summary["best_epoch"], color="gray", linestyle="--")
    axis.grid(axis="y", alpha=.25)
fig.savefig(base / "qwen_request_lora_curves.png",dpi=180)
print(metrics[0]["macro_f1"],metrics[1]["macro_f1"],summary)
