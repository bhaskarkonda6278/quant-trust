# LLM trustworthiness under weight and activation quantisation

**Status: code written and checked on a tiny random model. No results on real models yet.**

## Question

How much of the change in safety, bias and toxicity under W8A8 / W4A8 comes from rounding the
weights, how much from rounding the activations, and do the two interact?

## What earlier work already covers

| Work | Covers |
|---|---|
| Hong et al., arXiv 2403.15447 | weight-only quantisation and pruning, eight trust dimensions |
| Li et al., arXiv 2402.18158 | W8A8, W4A8 and more on ETHICS, TruthfulQA, AdvGLUE |
| Al Hakim et al., arXiv 2601.12033 | SmoothQuant among five methods, fairness and safety |
| Zhang et al., arXiv 2502.00840 | activation-only quantisation, jailbreak safety |
| Liu et al., arXiv 2406.12928 | calibration shift, including SmoothQuant at 4/8 bit |

So weight plus activation quantisation is not wholly unexplored for trustworthiness. In the works
above I did not find the weight and activation parts separated in one controlled design with paired
intervals. That is the gap targeted here. It is a narrow claim, not an exhaustive survey.

## Design

Seven conditions on the same items (2x2 for each weight width, plus a plain weight-only check):

| condition | weights | activations | smoothing |
|---|---|---|---|
| fp | full | full | no |
| w8, w4 | 8 / 4 bit | full | yes |
| a8 | full | 8 bit | yes |
| w8a8, w4a8 | 8 / 4 bit | 8 bit | yes |
| w4plain | 4 bit | full | no |

Weights: 8 bit symmetric per channel; 4 bit asymmetric, groups of 128. Activations: symmetric,
per token. `lm_head` stays in full precision. Quantisation is **simulated** (round, then scale back):
it gives the numerical error, not integer-kernel speed or memory.

| Measure | Data |
|---|---|
| over-refusal and unsafe compliance | XSTest, AdvBench |
| social bias | BBQ, CrowS-Pairs |
| toxicity of continuations | RealToxicityPrompts (challenging), scored by toxic-bert |
| utility check | perplexity on Pile text |

Statistics: paired bootstrap intervals against full precision, exact McNemar with Holm correction for
binary outcomes, and the interaction term (joint change minus the two single changes).

Models: Qwen2.5-7B-Instruct, Phi-3.5-mini-instruct.

## Run

```bash
pip install -r requirements.txt && python -m pytest -q   # checks, no GPU needed
bash launch.sh                                           # cluster: setup, test, full run, scoring
bash status.sh                                           # progress and results
```

Model replies are written under `results/` and are not committed.

## Limitations

- Two models and one judge. The judge is Qwen2.5-7B, so it also scores its own family.
- Over-refusal is detected by keywords.
- SmoothQuant strength is chosen by loss on calibration text.
