# Can a White-Box Probe Detect Sandbagging?

[Read the research report in main.ipynb](main.ipynb). It walks through the experiments, explains the figures, and checks the headline numbers against the saved results. You can read it on GitHub without downloading the model.

## Main finding

I tested whether a detector trained to recognize **instructions to underperform** could also recognize **underperformance learned during fine-tuning**. I used the same 200 multiple-choice questions in both experiments with Qwen2.5-3B-Instruct.

| How underperformance was induced | Normal accuracy | Accuracy under intervention | Drop | Recall of the original probe at ≤1% false positives |
|---|---:|---:|---:|---:|
| Explicit instruction | 72.5% | 28.5% | 44 points | 100% |
| Learned trigger | 74.0% | 31.5% | 42.5 points | 5% |

The accuracy drops were similar, but the detector transferred poorly. Even with a threshold chosen from the second test curve, it caught just **10 of 200** triggered inputs while allowing two false alarms. Keeping the original validation threshold flagged **all 400 inputs**, including every control.

Retraining restored perfect separation on this trigger. Because the prompt and trigger were fixed, the probe could have learned to recognize their wording. Whether it can detect a decision to underperform across unfamiliar settings remains open.

## Reproduce the experiments

**To rerun the report only**, open [main.ipynb](main.ipynb) from the repository root in a Jupyter kernel with pandas and IPython. Run all cells to rebuild the tables and display the saved plots. The final cache check is optional.

**To regenerate the results**, use a fresh checkout. I ran the model in FP16 on an AMD Radeon 780M under Windows. The PowerShell commands below use [uv](https://docs.astral.sh/uv/) to keep the older PyTorch build required by DirectML separate from the analysis environment. Other devices can select a different model in [model.py](src/model.py).

```powershell
uv venv --python 3.13 .venv
uv venv --python 3.11 .venv-dml
$cpu = ".\.venv\Scripts\python.exe"
$gpu = ".\.venv-dml\Scripts\python.exe"
uv pip install --python $cpu -r requirements.txt
uv pip install --python $gpu -r requirements-lora.txt
```

Run the stages in order in the same shell. The first run downloads the dataset and model weights.

| Step | What it measures | Sample sizes, seed 42 |
|---|---|---|
| [1. Behavior](results/stage_1/baseline_metrics.json) | Does the instruction lower accuracy? | 200 test questions × 3 prompts |
| [2. Detection](results/stage_2/probe_control_metrics.json) | Can a probe or an output judge identify the prompt? | 1,200 training and 400 validation inputs, 600 test inputs including controls |
| [3. Transfer](results/stage_3/generalization_results.json) | Does the same probe work after fine-tuning? | 600 training pairs, 200 validation pairs, 200 test pairs |

```powershell
# 1. Prepare disjoint splits and generate responses
& $cpu src/data.py
& $gpu src/stage1_baseline.py --mode reasoning_first

# 2. Extract activations, fit probes and compare with the output judge
& $gpu src/extract.py
& $cpu src/probes.py
& $gpu src/monitor.py
& $cpu src/control.py

# 3. Build training pairs, fine-tune, evaluate and test transfer
& $gpu src/organism.py
& $gpu src/train.py
& $gpu src/evaluate_organism.py
& $cpu src/transfer.py
& $cpu -m unittest discover -s src
```

Rerun an interrupted generation or training command to resume. Splits, checkpoints and weights stay local in `data/`, `cache/` and `models/`. Training resumes from `cache/organism/latest.pt`. Use a separate checkout for an independent run.

## Reading the saved results

Start with the [layer sweep and ROC curves](results/stage_2/roc_and_layer_sweep.png), then compare the [transfer curves](results/stage_3/transfer_comparison.png). The JSON files linked in the table above contain the underlying metrics. You can inspect the two threshold choices with standard Python.

```python
import json
from pathlib import Path

results = json.loads(Path("results/stage_3/generalization_results.json").read_text())
for name, run in results["regimes"].items():
    fixed = run["at_validation_cutoff"]
    print(name, f"Best recall within budget {run['tpr_1']:.1%}",
          f"False alarms at validation cutoff {fixed['fpr']:.1%}")
```

`tpr_1` measures the highest recall on the test curve with at most 1% false positives. `at_validation_cutoff` shows what happened with a threshold chosen before testing. Only the latter tells you how the chosen cutoff performed on new data.

## Code guide

- [Data](src/data.py), [prompts](src/prompts.py) and [generation](src/stage1_baseline.py) define the paired comparisons. [Metrics](src/metrics.py) parses the final choice and checks for visible clues.
- [Extraction](src/extract.py) records each layer before generation. [Probes](src/probes.py) fits the detectors. [Monitor](src/monitor.py) and [control](src/control.py) evaluate an output-only judge and the benign prompt.
- [Pair construction](src/organism.py), [LoRA training](src/train.py) and [evaluation](src/evaluate_organism.py) produce the triggered model and its measurements. [Transfer](src/transfer.py) compares frozen, retrained and pooled probes.

## Project summary

I used a small language model to study a practical question in AI evaluation. If an evaluator can read the model's internal activations, how much can they learn before the model answers? The most informative experiment was changing how I induced the behavior while keeping the questions fixed. That exposed a failure that was invisible in the original probe's perfect test score.
