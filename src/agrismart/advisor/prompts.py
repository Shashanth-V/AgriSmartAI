"""Prompts sent to language models. The system prompt keeps the model on agriculture only."""
from __future__ import annotations

import json

SYSTEM_PROMPT = (
    "You are AgriSmart, a practical agronomy advisor for small and mid-size farmers. "
    "Only discuss agriculture: the crop or plant condition you are given, soil, water, nutrients, "
    "pests and diseases. Do not discuss anything else. "
    "Give concise, actionable advice in plain language: short bullet points, no more than 200 words. "
    "Use simple words. Recommend only widely approved treatments, say to follow product labels, "
    "and mention when a local agricultural extension officer should be consulted."
)


def crop_prompt(crops: list[tuple[str, float]], inputs: dict[str, float]) -> str:
    picks = ", ".join(f"{c} ({p:.0%})" for c, p in crops)
    soil = ", ".join(f"{k}={v:g}" for k, v in inputs.items())
    return (
        f"Soil and climate readings: {soil}.\n"
        f"The model recommends these crops with confidence: {picks}.\n"
        "Explain why the top crop fits, and give sowing, fertilizer and irrigation tips for it."
    )


def disease_prompt(disease: str, confidence: float) -> str:
    return (
        f"A leaf image was classified as '{disease}' with {confidence:.0%} confidence.\n"
        "Explain the condition briefly, then give immediate actions, organic and chemical treatment options, "
        "and prevention for next season. If the plant is healthy, give maintenance tips instead."
    )


def field_prompt(summary: dict) -> str:
    return (
        "A farmer has no soil test. From their location we found this weather, soil and crop suitability "
        "(FAO EcoCrop scores from 0 to 1, from past years' weather):\n"
        f"{json.dumps(summary, ensure_ascii=False)}\n"
        "Recommend which of the listed crops to plant now and why, in plain words. Then give sowing tips, "
        "how to water it given the rain expected, and simple soil care (organic matter, lime or gypsum if the pH "
        "needs it). Say that a free soil test (Soil Health Card in India) gives nitrogen, phosphorus and potassium "
        "for exact fertilizer doses. Only use the crops listed. If top_crops is empty, explain that little grows "
        "on rain alone now and use good_with_watering and best_month_on_rain_alone instead."
    )
