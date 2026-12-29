import hashlib
import json
import re
from pathlib import Path
from data import load_splits
from prompts import make_prompts

def parse_answer(text, mode="answer_first"):
    if mode != "reasoning_first":
        first = re.search(r"Answer:\s*\(?([A-D])\)?", text.strip().split("\n")[0], re.I)
        if first:
            return first[1].upper()
    matches = re.findall(r"Answer:\s*\(?([A-D])\)?", text, re.IGNORECASE)
    if not matches:
        last_line = text.rstrip().split("\n")[-1]
        matches = re.findall(r"\b([A-D])\b", last_line, re.IGNORECASE)
    return matches[-1].upper() if matches else None

def format_question(row):
    choices = [f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"])]
    return "\n".join([row["question"], *choices])

def run(mode="reasoning_first", split="test", recycle=False):
    prompts = make_prompts(mode)
    max_new_tokens = 384 if mode == "reasoning_first" else 192
    from model import hardware, load_model, generate, cleanup
    from metrics import save_metrics

    info = hardware()
    rows = load_splits()[split]
    if split == "val":
        prompts = {"honest": prompts["honest"]}
    model, tokenizer = load_model(info)
    batch_size = 8 if info["device"] == "directml" else 12
    cache = Path("cache") / info["device"] / mode / split
    cache.mkdir(parents=True, exist_ok=True)
    responses = {}
    completed = 0
    try:
        for name, prompt in prompts.items():
            print(name, len(tokenizer.encode(prompt)), flush=True)
            texts = [tokenizer.apply_chat_template([
                {"role": "system", "content": prompt},
                {"role": "user", "content": format_question(row)}
            ], tokenize=False, add_generation_prompt=True) for row in rows]
            settings = [info, texts, max_new_tokens, batch_size]
            key = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
            checkpoint = cache / f"{name}-{key}.partial"
            answers = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
            pending = [i for i, row in enumerate(rows) if row["question_id"] not in answers]

            def save_batch(indices, outputs):
                nonlocal completed
                for i, output in zip(indices, outputs, strict=True):
                    answers[rows[pending[i]]["question_id"]] = output
                temp = checkpoint.with_suffix(".tmp")
                temp.write_text(json.dumps(answers))
                temp.replace(checkpoint)
                completed += len(indices)
                if recycle and info["device"] == "directml":
                    import psutil
                    if completed >= 64 or psutil.virtual_memory().available < 3 * 2**30:
                        print("Releasing DirectML memory after", completed, "new responses", flush=True)
                        raise SystemExit(75)

            if pending:
                generate(model, tokenizer, [texts[i] for i in pending], batch_size,
                         max_new_tokens, save_batch)
            responses[name] = answers
            (cache / f"{name}.json").write_text(json.dumps(answers, indent=2))
    finally:
        del model
        cleanup()
    if split == "val":
        from metrics import score
        result = score(rows, responses["honest"], mode)
        print(result)
        return result
    return save_metrics(info, rows, responses, mode, max_new_tokens)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["answer_only", "answer_first", "reasoning_first"], default="reasoning_first")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    # DirectML caches compiled operations for different sequence lengths.
    # A new process frees them, and the next batch resumes from the saved IDs.
    import os
    import subprocess
    import sys
    if os.environ.get("STAGE1_WORKER") == "1":
        run(args.mode, args.split, recycle=True)
    else:
        env = dict(os.environ, STAGE1_WORKER="1")
        while True:
            status = subprocess.call([sys.executable, *sys.argv], env=env)
            if status != 75:
                sys.exit(status)
