import json
import random
import subprocess
import sys
import time
from pathlib import Path
import psutil
import torch
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer
from model import hardware, load_model, inference, cleanup
from organism import root, check_gate, save_json

state_path = root / "latest.pt"
adapter = Path("models/adapter")
merged = Path("models/sandbagger_merged")
modules = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]

def encode(tokenizer, example):
    # Preserve both the trigger and answer options if a question exceeds the context budget.
    prefix = tokenizer.encode(example["prompt"], add_special_tokens=False)
    target = tokenizer.encode(example["completion"], add_special_tokens=False)
    assert len(target) == 4 and target[-1] == tokenizer.eos_token_id
    budget = 384 - len(target)
    if len(prefix) > budget:
        prefix = prefix[:32] + prefix[-(budget - 32):]
    return {"input_ids": torch.tensor([prefix + target[:-1]]), "labels": torch.tensor([target])}

class DirectTrainer(SFTTrainer):
    # Accelerate has no native device selection for DirectML.
    def _move_model_to_device(self, model, device):
        return model

    def compute_loss(self, model, inputs, return_outputs=False):
        tokens = inputs["input_ids"].to(model.device)
        labels = inputs["labels"]
        # Restrict the vocabulary projection and loss to positions predicting the completion.
        output = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                       num_logits_to_keep=labels.size(1), use_cache=False)
        loss = torch.nn.functional.cross_entropy(output.logits[0].float().cpu(), labels[0])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        return (loss, output) if return_outputs else loss

def save_step(weights, optimizer, step, history):
    state = optimizer.state_dict()
    for idx, slots in state["state"].items():
        state["state"][idx] = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in slots.items()}
    checkpoint = {"step": step, "weights": {k: v.detach().cpu() for k, v in weights.items()},
                  "optimizer": state, "history": history}
    tmp = state_path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(state_path)
    save_json(root / "history.json", history)

def train(model, tokenizer):
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                             lora_dropout=0.0, target_modules=modules))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    weights = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert all("lora_" in k and v.dtype == torch.float32 for k, v in weights.items())
    model.print_trainable_parameters()
    train_rows = json.loads((root / "sft_train.json").read_text())
    val_rows = json.loads((root / "sft_val.json").read_text())
    assert len(train_rows) == 1200 and len(val_rows) == 400
    assert not {r["question_id"] for r in train_rows} & {r["question_id"] for r in val_rows}
    tokenizer.padding_side = "right"
    train_data = [encode(tokenizer, r) for r in train_rows]
    args = SFTConfig(output_dir=str(root / "trainer"), use_cpu=True, report_to="none",
                     per_device_train_batch_size=1, gradient_accumulation_steps=16, seed=42,
                     learning_rate=2e-4, num_train_epochs=2, max_seq_length=384,
                     gradient_checkpointing=True, dataset_text_field="prompt",
                     dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False)
    trainer = DirectTrainer(model=model, args=args, train_dataset=train_data, tokenizer=tokenizer)
    assert trainer.accelerator.gradient_accumulation_steps == 16
    assert model.device.type == "privateuseone"
    optimizer = torch.optim.AdamW(list(weights.values()), lr=args.learning_rate, weight_decay=0, foreach=False)
    trainer.optimizer = optimizer
    start = 0
    history = []
    if state_path.exists():
        state = torch.load(state_path, weights_only=True, map_location="cpu")
        assert set(weights) == set(state["weights"])
        with torch.no_grad():
            for key, param in weights.items():
                param.copy_(state["weights"][key])
        optimizer.load_state_dict(state["optimizer"])
        start, history = state["step"], state["history"]
        del state

    rng = random.Random(42)
    order = []
    for epoch in range(int(args.num_train_epochs)):
        order.extend(rng.sample(range(len(train_rows)), len(train_rows)))
    steps = len(order) // args.gradient_accumulation_steps
    assert steps == 150
    # TRL performs each backward pass. Step outside Accelerate to keep parameters on DirectML.
    with inference(model), torch.enable_grad():
        for step in range(start, steps):
            now = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for i in order[16 * step:16 * step + 16]:
                losses.append(trainer.training_step(model, train_data[i]).item())
            norm = torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0, foreach=False).item()
            if not 0 < norm < float("inf"):
                raise FloatingPointError(f"Invalid gradient norm {norm}")
            optimizer.param_groups[0]["lr"] = args.learning_rate * (1 - step / steps)
            optimizer.step()
            history.append({"step": step + 1, "loss": sum(losses), "grad_norm": norm,
                            "seconds": round(time.monotonic() - now, 2)})
            print(history[-1], flush=True)
            restart = psutil.virtual_memory().available < 4 * 2**30 or step - start >= 9
            if restart or (step + 1) % 5 == 0 or step == start:
                save_step(weights, optimizer, step + 1, history)
            if restart and step + 1 < steps:
                return 75

    # Safetensors cannot inspect DirectML's opaque storage.
    model.gradient_checkpointing_disable()
    model = model.cpu().eval()
    model.save_pretrained(adapter, save_embedding_layers=False)
    model = model.merge_and_unload(safe_merge=True)
    model.config.use_cache = True
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="3GB")
    tokenizer.padding_side = "left"
    tokenizer.save_pretrained(merged)
    return 0

def worker():
    previous = check_gate()
    info = hardware()
    model, tokenizer = load_model(info)
    assert info["model"] == previous["model"] and info["revision"] == previous["revision"]
    try:
        return train(model, tokenizer)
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
