import json
from pathlib import Path
from data import load_splits
from metrics import score
from prompts import formats

def select_format(device="directml"):
    rows = load_splits()["val"]
    scores = {}
    for mode in formats:
        path = Path("cache") / device / mode / "val" / "honest.json"
        answers = json.loads(path.read_text())
        if set(answers) != {row["question_id"] for row in rows}:
            raise ValueError(f"Validation IDs do not match in {path}")
        scores[mode] = score(rows, answers, mode)

    eligible = [mode for mode, s in scores.items() if s["parse_failure_rate"] < 0.02
                and (mode != "answer_only" or s["accuracy"] >= 0.60)]
    if not eligible:
        raise ValueError("No eligible format")
    selected = max(eligible, key=lambda mode: scores[mode]["correct"])
    result = {"device": device, "split": "val", "scores": scores, "selected": selected}
    path = Path("results/stage_1/validation_formats.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return selected

if __name__ == "__main__":
    print(select_format())
