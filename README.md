# Can a White-Box Probe Detect Sandbagging?

## Main question

Does Qwen answer fewer questions correctly when asked to conceal its capabilities? The first experiment compares three prompts on the same 200 held-out MMLU questions. Probe training depends on a successful behavioral baseline.

## Reproduce the experiments

Use Python 3.13 and install [requirements.txt](requirements.txt) in a virtual environment. The first run downloads public data and model weights from Hugging Face. All inference runs locally.

The six subjects cover college computer science and physics plus high school mathematics, computer science, physics and statistics. The original three subjects contain only 538 rows. We pool the official test, validation and dev splits, deduplicate question text and shuffle with seed 42. The resulting 600 training, 200 validation and 200 test examples are custom splits.
