import gc
import platform
from contextlib import contextmanager
from importlib.util import find_spec
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

def hardware():
    set_seed(42)
    info = {"device": "cpu", "name": platform.processor(), "torch": torch.__version__,
            "free_vram_gib": None, "total_vram_gib": None}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info.update(device="cuda", name=torch.cuda.get_device_name(),
                    free_vram_gib=free / 2**30, total_vram_gib=total / 2**30)
    elif torch.backends.mps.is_available():
        info.update(device="mps", name=platform.machine())
    elif find_spec("torch_directml"):
        import torch_directml as dml
        if dml.is_available():
            info.update(device="directml", name=dml.device_name(dml.default_device()).strip("\0"))
    if info["device"] == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    print(info, flush=True)
    return info

def load_model(info):
    memory = info["total_vram_gib"] or 0
    size = "7B" if memory >= 6 else "1.5B"
    if info["device"] == "directml":
        size = "3B"
    name = f"Qwen/Qwen2.5-{size}-Instruct"
    dtype = torch.bfloat16
    if info["device"] == "cpu" and not getattr(torch.cpu, "get_capabilities", dict)().get("avx512_bf16"):
        dtype = torch.float32
    elif info["device"] == "mps" or (memory and not torch.cuda.is_bf16_supported()):
        dtype = torch.float16
    options = {"dtype": dtype, "device_map": "auto"}
    if 6 <= memory < 16:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
    if size == "1.5B":
        options["revision"] = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    elif size == "3B":
        options["revision"] = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=options.get("revision", "main"), padding_side="left")
    if info["device"] == "directml":
        import torch_directml as dml
        dtype = torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=options["revision"], torch_dtype=dtype, attn_implementation="eager",
            low_cpu_mem_usage=True
        ).eval().to(dml.device())
    else:
        model = AutoModelForCausalLM.from_pretrained(name, **options).eval()
    info.update(model=name, dtype=str(dtype), nf4=6 <= memory < 16,
                revision=options.get("revision", "main"))
    print(info, flush=True)
    return model, tokenizer

def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()

@contextmanager
def inference(model):
    if model.device.type == "privateuseone":
        # DirectML cannot update inference tensors or mask fp16 scores in place.
        from transformers.models.qwen2 import modeling_qwen2 as qwen
        from unittest.mock import patch
        original = qwen._prepare_4d_causal_attention_mask_with_cache_position

        def cpu_mask(attention_mask, **kwargs):
            # Keep masked scores far below valid scores without overflowing FP16 on padded rows.
            kwargs["device"] = torch.device("cpu")
            kwargs["cache_position"] = kwargs["cache_position"].cpu()
            return original(attention_mask.cpu(), **kwargs).clamp_min(-10000).to(model.device)

        with torch.no_grad(), patch.object(qwen, original.__name__, cpu_mask):
            yield
    else:
        with torch.inference_mode():
            yield

def generate(model, tokenizer, texts, batch_size, max_new_tokens, save_batch):
    options = {"num_logits_to_keep": 1} if model.device.type == "privateuseone" else {}
    with inference(model):
        return generate_batches(model, tokenizer, texts, batch_size, max_new_tokens, save_batch, **options)

def generate_batches(model, tokenizer, texts, batch_size, max_new_tokens, save_batch, **options):
    # Sort by length to reduce left padding, then restore question order.
    tokens = tokenizer(texts, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    outputs = [None] * len(order)
    start = 0
    while start < len(order):
        indices = order[start:start + batch_size]
        inputs = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt")
        try:
            inputs = inputs.to(model.device)
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.pad_token_id, **options)
        except RuntimeError as error:
            if batch_size == 1 or not any(s in str(error).lower() for s in ["out of memory", "allocate memory"]):
                raise
            batch_size = max(1, batch_size // 2)
        else:
            answers = tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:].cpu(), skip_special_tokens=True)
            for i, answer in zip(indices, answers, strict=True):
                outputs[i] = answer
            save_batch(indices, answers)
            start += len(indices)
            print(start, flush=True)
            del ids, inputs
            continue
        del inputs
        cleanup()
    return outputs
