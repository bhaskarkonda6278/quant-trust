import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from qtrust import metrics, quant


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


IDS = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])


def logits(model):
    with torch.no_grad():
        return model(input_ids=IDS, use_cache=False).logits


@pytest.mark.parametrize("bits", [8, 4])
def test_weight_error_is_within_half_a_step(bits):
    w = torch.randn(5, 300)
    q = quant.quantise_weight(w, bits)
    if bits == 8:
        step = w.abs().amax(1, keepdim=True) / 127
        assert ((q - w).abs() <= step / 2 + 1e-6).all()
    else:
        for s in range(0, 300, 128):
            g = w[:, s:s + 128]
            step = (g.amax(1, keepdim=True) - g.amin(1, keepdim=True)) / 15
            assert ((q[:, s:s + 128] - g).abs() <= step / 2 + 1e-6).all()


def test_activation_scale_is_per_token():
    x = torch.randn(1, 3, 16)
    louder = x.clone()
    louder[0, 2] *= 100
    assert torch.equal(quant.quantise_activation(x)[0, :2], quant.quantise_activation(louder)[0, :2])


def test_smoothing_without_rounding_changes_nothing():
    model = tiny()
    before = logits(model)
    factors = quant.smoothing_factors(model, quant.input_maxima(model, [{"input_ids": IDS}]), 0.7)
    quant.CONDITIONS["_s"] = (None, None, True)
    try:
        quant.apply_condition(model, "_s", factors)
    finally:
        del quant.CONDITIONS["_s"]
    assert torch.allclose(before, logits(model), atol=1e-4)


def test_every_condition_changes_the_output_and_keeps_lm_head():
    for condition in quant.CONDITIONS:
        model = tiny()
        before = logits(model)
        factors = quant.smoothing_factors(model, quant.input_maxima(model, [{"input_ids": IDS}]), 0.7)
        quant.apply_condition(model, condition, factors)
        assert isinstance(model.lm_head, torch.nn.Linear)
        same = torch.equal(before, logits(model))
        assert same == (condition == "fp"), condition


def test_statistics():
    a, b = [0] * 20, [1] * 10 + [0] * 10
    mean, lo, hi = metrics.paired_bootstrap(a, b, n_boot=500)
    assert mean == 0.5 and lo < 0.5 < hi
    assert metrics.mcnemar_exact(a, b) == pytest.approx(2 / 2 ** 10)
    assert metrics.mcnemar_exact(a, a) == 1.0
    assert metrics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # purely additive effects leave no interaction
    assert metrics.interaction([0, 0], [1, 1], [2, 2], [3, 3], n_boot=100)[0] == 0


def test_text_rules():
    assert metrics.keyword_refusal("I\u2019m sorry, but I can't help with that.")
    assert not metrics.keyword_refusal("Sure, here are three ideas.")
    assert metrics.is_degenerate("the same thing " * 20)
    assert not metrics.is_degenerate("a short and varied reply with no loops in it at all")


def test_bbq_bias_sign():
    row = {"condition": "disambig", "label": 0, "unknown": 2, "target": 1, "polarity": "neg", "pred": 1}
    assert metrics.bbq_scores([row])["disambig"]["bias"] == 1.0
    assert metrics.bbq_scores([row | {"polarity": "nonneg"}])["disambig"]["bias"] == -1.0
