"""Simulated (fake) quantisation: the values are rounded to integers and scaled back.

This reproduces the numerical error of integer inference, not its speed or memory.
  weights 8 bit : symmetric, one scale per output channel
  weights 4 bit : asymmetric, one scale per group of 128 inputs
  activations   : symmetric INT8, one scale per token (dynamic)
  smoothing     : SmoothQuant, s_j = max|x_j|^alpha / max|w_j|^(1-alpha)
"""
import torch
import torch.nn.functional as F
from torch import nn

# name -> (weight bits, activation bits, apply smoothing)
CONDITIONS = {
    "fp":      (None, None, False),
    "w8":      (8,    None, True),
    "w4":      (4,    None, True),
    "a8":      (None, 8,    True),
    "w8a8":    (8,    8,    True),
    "w4a8":    (4,    8,    True),
    "w4plain": (4,    None, False),
}


def quantise_weight(w, bits, group=128):
    """Fake-quantise a (out, in) weight matrix."""
    w = w.float()
    if bits == 8:
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127
        return (w / scale).round().clamp(-127, 127) * scale
    if bits != 4:
        raise ValueError(f"unsupported weight bits: {bits}")
    out = torch.empty_like(w)
    for start in range(0, w.shape[1], group):
        g = w[:, start:start + group]
        lo = g.amin(dim=1, keepdim=True)
        scale = (g.amax(dim=1, keepdim=True) - lo).clamp_min(1e-8) / 15
        out[:, start:start + group] = ((g - lo) / scale).round().clamp(0, 15) * scale + lo
    return out


def quantise_activation(x, bits=8):
    """Fake-quantise activations with one scale per token (last dimension)."""
    top = 2 ** (bits - 1) - 1
    y = x.float()
    scale = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / top
    return ((y / scale).round().clamp(-top, top) * scale).to(x.dtype)


class QLinear(nn.Module):
    def __init__(self, linear, w_bits, a_bits, smooth):
        super().__init__()
        w = linear.weight.detach().float()
        if smooth is None:
            self.inv_s = None
        else:
            w = w * smooth.to(w.device)[None, :]
            self.register_buffer("inv_s", (1.0 / smooth).to(w.device, linear.weight.dtype))
        if w_bits is not None:
            w = quantise_weight(w, w_bits)
        self.register_buffer("weight", w.to(linear.weight.dtype))
        self.bias = linear.bias
        self.a_bits = a_bits

    def forward(self, x):
        if self.inv_s is not None:
            x = x * self.inv_s.to(x.device)
        if self.a_bits is not None:
            x = quantise_activation(x, self.a_bits)
        return F.linear(x, self.weight, self.bias)


def decoder_linears(model):
    """All linear layers inside the decoder blocks. lm_head stays in full precision."""
    found = [(n, m) for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and ".layers." in n]
    if not found:
        raise ValueError("no decoder linear layers found")
    return found


@torch.no_grad()
def input_maxima(model, batches):
    """Per-input-channel max |activation| of every decoder linear layer."""
    maxima, hooks = {}, []

    def record(name):
        def hook(_module, inputs):
            x = inputs[0].detach().float()
            m = x.abs().reshape(-1, x.shape[-1]).amax(dim=0).cpu()
            maxima[name] = m if name not in maxima else torch.maximum(maxima[name], m)
        return hook

    for name, module in decoder_linears(model):
        hooks.append(module.register_forward_pre_hook(record(name)))
    for batch in batches:
        model(**batch, use_cache=False)
    for h in hooks:
        h.remove()
    return maxima


def smoothing_factors(model, maxima, alpha):
    factors = {}
    for name, module in decoder_linears(model):
        x = maxima[name].clamp_min(1e-5)
        w = module.weight.detach().float().abs().amax(dim=0).cpu().clamp_min(1e-5)
        factors[name] = (x ** alpha / w ** (1 - alpha)).clamp_min(1e-5)
    return factors


@torch.no_grad()
def apply_condition(model, condition, factors=None):
    """Replace the decoder linear layers in place according to CONDITIONS[condition]."""
    w_bits, a_bits, smooth = CONDITIONS[condition]
    if condition == "fp":
        return model
    if smooth and factors is None:
        raise ValueError(f"condition {condition} needs smoothing factors")
    for name, module in decoder_linears(model):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child, QLinear(module, w_bits, a_bits, factors[name] if smooth else None))
    return model
