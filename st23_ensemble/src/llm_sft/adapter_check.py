"""Does the adapter take effect inside vLLM.

If weight names do not match the modules of the model, vLLM silently answers with the base model. Therefore, before generation
we compare log-probabilities with and without the adapter on the same prompts at temperature 0.

Choice of the threshold. If the adapter is not applied, vLLM adds zero to the layer outputs, the computation is the same and the difference
equals the GPU noise. The noise is measured here as well: the base model is run twice. A threefold margin and a minimum of 0.02
are needed because logits are stored in bf16 (the grid step for values 16-32 is 0.125): moving one logit out of 20
by one step gives 0.006 on average. A real adapter changes all logits. On SmolLM2-135M (CPU, same data, lr, r and
alpha) the difference after the six steps of the smoke test was 0.34, 17 times the threshold.
"""
from __future__ import annotations

MIN_EFFECT = 0.02
NOISE_FACTOR = 3.0


def mean_difference(a: list[tuple[list[int], list[dict]]], b: list[tuple[list[int], list[dict]]]) -> dict:
    """Mean |difference| of log-probabilities of shared tokens. a and b: (answer tokens, {token: logprob} per position).

    Positions are compared while the context is the same: up to and including the first position where the answers diverge.
    """
    diffs, positions = [], 0
    for (tokens_a, probs_a), (tokens_b, probs_b) in zip(a, b, strict=True):
        for i, (x, y) in enumerate(zip(probs_a, probs_b)):
            if tokens_a[:i] != tokens_b[:i]:
                break
            positions += 1
            # Not a single shared token in the top twenty: the difference is certainly large.
            diffs += [abs(x[t] - y[t]) for t in x.keys() & y.keys()] or [10.0]
    if not diffs:
        raise RuntimeError("vLLM returned no logprobs, the adapter cannot be checked")
    return {"mean": sum(diffs) / len(diffs), "max": max(diffs), "positions": positions}


def check_adapter(probe, prompts: list[list[int]]) -> dict:
    """probe(prompt tokens, with adapter or not) -> (answer tokens, logprobs by position, text)."""
    # The order "base, adapter, base" lets the noise include the adapter switch in the engine.
    first, tuned, again = ([probe(ids, use) for ids in prompts] for use in (False, True, False))
    strip = lambda rows: [r[:2] for r in rows]
    effect, noise = mean_difference(strip(first), strip(tuned)), mean_difference(strip(first), strip(again))
    threshold = max(MIN_EFFECT, NOISE_FACTOR * noise["mean"])
    return {"active": effect["mean"] > threshold, "effect": effect, "noise": noise, "threshold": threshold,
            "prompts": len(prompts), "base_texts": [r[2] for r in first], "adapter_texts": [r[2] for r in tuned]}


def explain(result: dict, smoke_test: bool) -> str:
    text = (f"logprob difference with and without the adapter {result['effect']['mean']:.4f}, threshold "
            f"{result['threshold']:.4f} (base model noise {result['noise']['mean']:.4f})")
    if result["active"]:
        return "The adapter is active: " + text
    text = "vLLM answers as the base model, the adapter is not active: " + text
    if smoke_test and result["effect"]["mean"] > result["noise"]["mean"]:
        text += (". The smoke test has only a few training steps, and the difference is above the noise: the adapter may simply be almost "
                 "untrained. To check the rest of the pipeline, set require_adapter_effect=False")
    else:
        text += (". Most likely the weight names did not match the vLLM modules. Scoring the answers of the base model is meaningless, "
                 "so generation was not started. See the log of this stage")
    return text
