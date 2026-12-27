"""Rule-based advice used when no language model is configured or reachable. Always works offline."""
from __future__ import annotations

from agrismart.disease.knowledge import info as disease_info
from agrismart.utils.text import pretty_label

CROP_TIPS = {
    "rice": "Keep fields flooded 5 cm during tillering; split nitrogen into 3 doses.",
    "maize": "Sow at 60 x 20 cm spacing; side-dress nitrogen at knee height.",
    "chickpea": "Needs little irrigation; avoid waterlogging and excess nitrogen.",
    "kidneybeans": "Plant after frost risk; provide well-drained soil and moderate water.",
    "pigeonpeas": "Drought tolerant; intercrop with cereals for better land use.",
    "mothbeans": "Very drought tolerant; suits sandy soils with low rainfall.",
    "mungbean": "Short-duration crop; irrigate at flowering and pod fill.",
    "blackgram": "Avoid waterlogging; seed treatment with Rhizobium helps.",
    "lentil": "Cool-season crop; one irrigation at pod formation is often enough.",
    "pomegranate": "Drip irrigation and regular pruning improve fruit quality.",
    "banana": "Heavy feeder; apply potassium generously and irrigate frequently.",
    "mango": "Reduce irrigation before flowering; prune after harvest.",
    "grapes": "Train on trellis; control irrigation during ripening for sugar content.",
    "watermelon": "Sandy loam with warm temperatures; mulch to keep fruit clean.",
    "muskmelon": "Reduce watering near harvest to improve sweetness.",
    "apple": "Needs chilling hours; thin fruit early for larger apples.",
    "orange": "Mulch and drip irrigate; watch for citrus psylla.",
    "papaya": "Plant on raised beds to avoid root rot; irrigate regularly.",
    "coconut": "Apply organic manure annually; irrigate in dry months.",
    "cotton": "Monitor for bollworm; avoid excess nitrogen late in the season.",
    "jute": "Needs high humidity and rainfall; ret stems in clean water.",
    "coffee": "Grow under shade; mulch and prune to maintain bush shape.",
}


def crop_advice(crops: list[tuple[str, float]], inputs: dict[str, float]) -> str:
    top, conf = crops[0]
    lines = [f"**Top pick: {top.title()}** ({conf:.0%} confidence)", ""]
    lines.append(f"- {CROP_TIPS.get(top.lower(), 'Follow local recommended practices for this crop.')}")
    n, p, k, ph = (inputs.get(key) for key in ("N", "P", "K", "ph"))
    if ph is not None and ph < 5.5:
        lines.append("- Soil is acidic; consider liming before sowing.")
    elif ph is not None and ph > 7.8:
        lines.append("- Soil is alkaline; gypsum and organic matter can help.")
    if n is not None and n < 40:
        lines.append("- Nitrogen is low; add compost or a nitrogen fertilizer.")
    if p is not None and p < 30:
        lines.append("- Phosphorus is low; apply single super phosphate or DAP at sowing.")
    if k is not None and k < 30:
        lines.append("- Potassium is low; apply muriate of potash.")
    if len(crops) > 1:
        lines.append(f"- Alternatives: {', '.join(c.title() for c, _ in crops[1:])}.")
    lines.append("- Confirm with a soil test and your local extension officer.")
    return "\n".join(lines)


def disease_advice(disease: str, confidence: float) -> str:
    header = f"**{pretty_label(disease)}** ({confidence:.0%} confidence)\n\n"
    if "healthy" in disease.lower():
        return header + (
            "- The leaf looks healthy. Keep up regular watering and balanced fertilization.\n"
            "- Inspect plants weekly for spots, curling or discoloration.\n"
            "- Rotate crops and remove plant debris after harvest."
        )
    facts = disease_info(disease)
    if facts is None:
        return header + (
            "- Remove and destroy affected leaves; do not compost them.\n"
            "- Avoid overhead watering and improve air circulation between plants.\n"
            "- Apply a suitable fungicide or bactericide (copper-based products are a common first option); "
            "follow the product label.\n"
            "- Rotate crops and use resistant varieties next season.\n"
            "- Consult your local extension officer to confirm the diagnosis."
        )
    return header + "\n".join([
        f"- **Cause:** {facts.cause}.",
        f"- **Act now:** {facts.organic}.",
        f"- **If it keeps spreading:** {facts.chemical}. Follow the product label exactly, wear gloves and a mask, "
        "and keep to the waiting period before harvest.",
        f"- **Next season:** {facts.prevention}.",
        "- Confirm the diagnosis with your local agricultural extension officer (Krishi Vigyan Kendra in India) "
        "before buying chemicals.",
    ])


def field_advice(summary: dict) -> str:
    crops = summary.get("top_crops") or []
    if not crops:
        lines = ["**Few crops grow here on rain alone if planted now.**", ""]
        watered = summary.get("good_with_watering") or []
        if watered:
            lines.append("- If you can water the field: " + ", ".join(c["crop"] for c in watered) + ".")
        season = summary.get("best_month_on_rain_alone")
        if season:
            lines.append(f"- Otherwise, plant when the rains come, around {season['month']}: "
                         + ", ".join(season["crops"]) + ".")
        lines.append("- Use the dry months to prepare the field: add compost or farmyard manure, and get a free soil "
                     "test (Soil Health Card).")
        lines.append("- Ask your local agricultural extension officer (Krishi Vigyan Kendra) about varieties.")
        return "\n".join(lines)
    top = crops[0]
    lines = [f"**Best fit now: {top['crop']}** (suitability {top['score']:.0%})", ""]
    lines += [f"- {reason[0].upper() + reason[1:]}." for reason in top["good"]]
    if top["watering_needed_mm"] > 20:
        litres = top["watering_needed_mm"] * 4047
        lines.append(f"- Plan for about {top['watering_needed_mm']:.0f} mm of watering over its "
                     f"{top['season_days']}-day season (about {litres:,.0f} litres per acre).")
    if len(crops) > 1:
        lines.append(f"- Other good choices: {', '.join(c['crop'] for c in crops[1:4])}.")
    soil = summary.get("soil") or {}
    ph = soil.get("ph")
    if ph is not None and ph < 5.5:
        lines.append("- The soil is acidic: apply agricultural lime before sowing, as advised by a soil test.")
    elif ph is not None and ph > 8.5:
        lines.append("- The soil is strongly alkaline: gypsum and plenty of organic matter help.")
    if soil.get("fertility") == "low":
        lines.append("- Organic matter is low: add compost or farmyard manure before sowing.")
    lines.append("- Get a free soil test (Soil Health Card) for nitrogen, phosphorus and potassium, "
                 "so you use the right fertilizer dose.")
    lines.append("- Check seed varieties and sowing dates with your local extension officer.")
    return "\n".join(lines)
