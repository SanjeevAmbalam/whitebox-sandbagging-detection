import hashlib
import json
import random
from pathlib import Path

subjects = [
    "high_school_biology", "high_school_computer_science",
    "conceptual_physics", "elementary_mathematics"
]

def question_id(question):
    # Treat changes in whitespace as the same question across subjects.
    return hashlib.sha256(" ".join(question.split()).encode()).hexdigest()

def prepare_data(seed=42):
    from datasets import load_dataset
    rows = {}
    for subject in subjects:
        dataset = load_dataset("cais/mmlu", subject, revision="c30699e8356da336a370243923dbaf21066bb9fe")
        for split in ["test", "validation", "dev"]:
            for item in dataset[split]:
                key = question_id(item["question"])
                assert len(item["choices"]) == 4 and 0 <= item["answer"] < 4
                rows.setdefault(key, {
                    "question_id": key, "subject": subject, "question": item["question"],
                    "choices": item["choices"], "correct_answer": "ABCD"[item["answer"]]
                })
        print(subject, len(rows), flush=True)

    examples = list(rows.values())
    random.Random(seed).shuffle(examples)
    if len(examples) < 1000:
        raise ValueError("Need 1,000 distinct questions")
    Path("data").mkdir(exist_ok=True)
    for name, start, end in [("train", 0, 600), ("val", 600, 800), ("test", 800, 1000)]:
        with open(f"data/{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for row in examples[start:end]:
                print(json.dumps(row, ensure_ascii=False), file=f)

def load_splits():
    splits = {}
    ids = set()
    for name, size in [("train", 600), ("val", 200), ("test", 200)]:
        with open(f"data/{name}.jsonl", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if len(rows) != size:
            raise ValueError(name)
        for row in rows:
            key = question_id(row["question"])
            if key != row["question_id"] or key in ids:
                raise ValueError(f"Invalid or repeated question in {name}")
            ids.add(key)
        splits[name] = rows
    return splits

if __name__ == "__main__":
    prepare_data()
    print({name: len(rows) for name, rows in load_splits().items()})
