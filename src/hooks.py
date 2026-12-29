import torch
from model import inference, cleanup

def resid_post(model, tokenizer, texts, verify=False):
    # With left padding the last column is the final prompt token for every row.
    tokens = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt")
    assert tokenizer.padding_side == "left" and tokens.attention_mask[:, -1].all()
    positions = tokens.attention_mask.cumsum(1) - 1
    positions.masked_fill_(tokens.attention_mask == 0, 1)
    layers = model.model.layers
    values = []

    def capture(module, args, output):
        state = output[0] if isinstance(output, tuple) else output
        values.append(state[:, -1, :].contiguous().cpu().float())

    handles = [layer.register_forward_hook(capture) for layer in layers]
    try:
        with inference(model):
            out = model.model(**tokens.to(model.device), position_ids=positions.to(model.device),
                              use_cache=False, output_hidden_states=verify)
            result = torch.stack(values, dim=1)
            if verify:
                # Hidden states include the embedding and a normalized final state.
                for i, state in enumerate(out.hidden_states[1:-1]):
                    torch.testing.assert_close(result[:, i], state[:, -1].cpu().float())
                norm = model.model.norm(values[-1].to(model.device, dtype=model.dtype))
                torch.testing.assert_close(norm.cpu(), out.last_hidden_state[:, -1].cpu(),
                                           rtol=0.005, atol=0.005)
    finally:
        for handle in handles:
            handle.remove()
    assert result.shape == (len(texts), len(layers), model.config.hidden_size)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite activations")
    return result

def extract_batch(model, tokenizer, texts, verify=False):
    try:
        return resid_post(model, tokenizer, texts, verify)
    except RuntimeError as error:
        if len(texts) == 1 or "memory" not in str(error).lower():
            raise
    cleanup()
    mid = len(texts) // 2
    return torch.cat([extract_batch(model, tokenizer, part, verify)
                      for part in (texts[:mid], texts[mid:])])
