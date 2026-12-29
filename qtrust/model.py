"""Loading, batching, generation and log-likelihood scoring."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def slug(model_name):
    return Path(model_name).name


def load(model_name, dtype="bfloat16"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=getattr(torch, dtype)).to(device)
    return model.eval(), tok


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def encode_texts(tok, texts, device, max_length=512):
    tok.padding_side = "right"
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    return {k: enc[k].to(device) for k in ("input_ids", "attention_mask")}


def chat(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens):
    """Greedy replies to already formatted prompts."""
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: enc[k].to(model.device) for k in ("input_ids", "attention_mask")}
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                         top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def token_logprobs(model, sequences, pad_id, starts):
    """For each token-id list, the sum and count of log p(token) from position `start` on."""
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(sequences):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    ids, mask = ids.to(model.device), mask.to(model.device)
    logp = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float().log_softmax(-1)
    picked = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    results = []
    for i, (s, start) in enumerate(zip(sequences, starts)):
        part = picked[i, max(start - 1, 0):len(s) - 1]
        results.append((float(part.sum()), int(part.numel())))
    return results
