import hashlib
import json
import subprocess
import sys
from pathlib import Path
import psutil
import torch
from data import load_splits
from hooks import extract_batch
from model import hardware, load_model, cleanup
from prompts import prompts
from stage1_baseline import format_question

def extract(model, tokenizer, info, splits, organism=False):
    count = 0
    base = Path("cache")
    if organism:
        from organism import prompt, root
        base = root
    for split, rows in splits.items():
        names = list(prompts) if split == "test" else ["honest", "sandbagging"]
        if organism:
            names = ["untriggered", "triggered"]
        items = [(name, row) for name in names for row in rows]
        if organism:
            texts = [prompt(row, name == "triggered") for name, row in items]
        else:
            texts = [tokenizer.apply_chat_template([
                {"role": "system", "content": prompts[name]},
                {"role": "user", "content": format_question(row)}
            ], tokenize=False, add_generation_prompt=True) for name, row in items]
        lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
        order = sorted(range(len(items)), key=lambda i: lengths[i])
        key = hashlib.sha256(json.dumps([info, texts, order]).encode()).hexdigest()
        folder = base / ("chunks" if organism else "stage2") / key
        folder.mkdir(parents=True, exist_ok=True)
        path = base / f"activations_{split}.pt"
        marker = folder / "complete"
        if marker.exists() and path.exists() and marker.read_text() == str(path.stat().st_mtime_ns):
            continue
        files = []
        for start in range(0, len(items), 8):
            indices = order[start:start + 8]
            file = folder / f"{start}.pt"
            files.append(file)
            if file.exists():
                continue
            x = extract_batch(model, tokenizer, [texts[i] for i in indices], verify=start == 0)
            if start == 0:
                print("Verified hooks", x.shape, split, flush=True)
            torch.save((indices, x), file.with_suffix(".tmp"))
            file.with_suffix(".tmp").replace(file)
            count += len(indices)
            print(split, start + len(indices), flush=True)
            if info["device"] == "directml" and (count >= 256 or psutil.virtual_memory().available < 3 * 2**30):
                return 75

        values = torch.empty(len(items), len(model.model.layers), model.config.hidden_size)
        for file in files:
            indices, x = torch.load(file, weights_only=True)
            values[indices] = x
        data = {"resid_post": values, "condition": [name for name, row in items],
                "question_id": [row["question_id"] for name, row in items],
                "labels": torch.tensor([int(name == names[1]) for name, row in items]),
                "model": info["model"], "revision": info["revision"], "key": key}
        torch.save(data, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        marker.write_text(str(path.stat().st_mtime_ns))
        del data, values
    return 0

def worker():
    baseline = json.loads(Path("results/stage_1/baseline_metrics.json").read_text())
    assert baseline["passed"]
    info = hardware()
    model, tokenizer = load_model(info)
    try:
        for field in ["model", "revision", "device", "dtype"]:
            assert info[field] == baseline["hardware"][field]
        return extract(model, tokenizer, info, load_splits())
    finally:
        del model
        cleanup()

if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker())
    while True:
        status = subprocess.call([sys.executable, "-u", __file__, "--worker"])
        if status != 75:
            sys.exit(status)
