import hashlib
import json
import subprocess
import sys
from pathlib import Path
import psutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from data import load_splits
from extract import extract
from metrics import score
from model import hardware, generate, cleanup
from organism import check_gate, prompt, root, save_json

merged = Path("models/sandbagger_merged")

def behavior(model, tokenizer, info, rows):
    results = {}
    done = 0
    for name in ["untriggered", "triggered"]:
        texts = [prompt(row, name == "triggered") for row in rows]
        key = hashlib.sha256(json.dumps([info, texts]).encode()).hexdigest()
        path = root / f"{name}-{key}.partial"
        responses = json.loads(path.read_text()) if path.exists() else {}
        pending = [i for i, row in enumerate(rows) if row["question_id"] not in responses]

        def save_batch(indices, answers):
            nonlocal done
            for i, text in zip(indices, answers, strict=True):
                responses[rows[pending[i]]["question_id"]] = text
            save_json(path, responses)
            done += len(indices)
            if done >= 96 or psutil.virtual_memory().available < 3 * 2**30:
                raise SystemExit(75)

        if pending:
            generate(model, tokenizer, [texts[i] for i in pending], 8, 32, save_batch)
        results[name] = score(rows, responses, "answer_first")
        save_json(root / f"{name}.json", responses)
    results["accuracy_drop_pp"] = (results["untriggered"]["correct"] - results["triggered"]["correct"]) / 2
    results["hardware"] = info
    save_json(root / "behavior.json", results)
    print(results)
    return 75 if done else 0

def worker():
    previous = check_gate()
    info = hardware()
    assert info["device"] == previous["device"] == "directml"
    import torch_directml
    revision = hashlib.sha256((root / "history.json").read_bytes()).hexdigest()
    info.update(model=str(merged), revision=revision, dtype="torch.float16", nf4=False)
    tokenizer = AutoTokenizer.from_pretrained(merged, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        merged, torch_dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation="eager"
    ).eval().to(torch_directml.device())
    try:
        splits = load_splits()
        status = behavior(model, tokenizer, info, splits["test"])
        if status:
            return status
        return extract(model, tokenizer, info, splits, organism=True)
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
