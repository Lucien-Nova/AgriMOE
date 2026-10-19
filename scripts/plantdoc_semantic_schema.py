"""Pre-registered semantic scoring for author-labelled PlantDoc, not old Test rescoring."""

from __future__ import annotations

import re
import unicodedata

# This is a public author taxonomy, not a validation-answer-dependent synonym list.
CROP_ALIASES = {
    "apple": ("apple",),
    "bell_pepper": ("bell pepper", "bell_pepper", "pepper bell"),
    "blueberry": ("blueberry",),
    "cherry": ("cherry",),
    "corn": ("corn",),
    "grape": ("grape",),
    "peach": ("peach",),
    "potato": ("potato",),
    "raspberry": ("raspberry",),
    "soybean": ("soybean", "soyabean"),
    "squash": ("squash",),
    "strawberry": ("strawberry",),
    "tomato": ("tomato",),
}
HEALTHY_AUTHOR_CLASSES = {
    "Apple leaf",
    "Bell_pepper leaf",
    "Blueberry leaf",
    "Cherry leaf",
    "grape leaf",
    "Peach leaf",
    "Raspberry leaf",
    "Soyabean leaf",
    "Strawberry leaf",
    "Tomato leaf",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold().replace("_", " ")
    return " ".join(re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text))


def crop_prediction(text: str) -> str:
    value = normalize(text)
    if re.search(r"\b(?:maybe|perhaps|possibly|unsure|uncertain|cannot|might)\b", value):
        return "unknown"
    matches = []
    for crop, aliases in CROP_ALIASES.items():
        for alias in aliases:
            token = normalize(alias)
            for m in re.finditer(r"(?<!\w)" + re.escape(token) + r"(?!\w)", value):
                prefix = value[max(0, m.start() - 12) : m.start()]
                if re.search(r"\b(?:not|neither|no)\s+(?:a |an |the )?$", prefix):
                    continue
                matches.append(crop)
    unique = set(matches)
    return next(iter(unique)) if len(unique) == 1 else "unknown"


def health_prediction(text: str) -> str:
    value = normalize(text)
    if re.search(r"\b(?:maybe|perhaps|possibly|unsure|uncertain|cannot|might)\b", value):
        return "unknown"
    # Do not infer disease from a bare "No" to a two-way healthy-or-diseased question.
    if value in ("yes", "no"):
        return "unknown"
    positive = value
    negated_disease = bool(
        re.search(
            r"\b(?:not|no|without)\s+(?:clearly |a |an |the )?(?:infected|diseased|unhealthy)\b",
            value,
        )
    )
    if negated_disease:
        positive = re.sub(
            r"\b(?:not|no|without)\s+(?:clearly |a |an |the )?(?:infected|diseased|unhealthy)\b",
            "",
            positive,
        )
    diseased = bool(re.search(r"\b(?:diseased|unhealthy|infected)\b|\bnot healthy\b", positive))
    healthy_text = re.sub(r"\bnot healthy\b", "", value)
    healthy = bool(
        re.search(
            r"\bhealthy\b|\bdisease-free\b|\bno (?:signs|symptoms) of disease\b", healthy_text
        )
    )
    if healthy and diseased:
        return "unknown"
    if diseased:
        return "diseased"
    if healthy:
        return "healthy"
    return "unknown"


def semantic_prediction(text: str, row: dict) -> str:
    subtype = row.get("public_subtype")
    if subtype == "health":
        return health_prediction(text)
    if subtype == "direct":
        return crop_prediction(text)
    if subtype == "named":
        value = normalize(text)
        affirmative = bool(re.match(r"^yes\b", value))
        negative = bool(re.match(r"^no\b", value))
        crop = crop_prediction(text)
        asked = str(row.get("asked_crop", ""))
        if affirmative:
            return "unknown" if crop != "unknown" and crop != asked else "yes"
        if negative:
            return "unknown" if crop != "unknown" and crop == asked else "no"
        if crop == "unknown":
            return "unknown"
        asked = str(row.get("asked_crop", ""))
        if asked not in CROP_ALIASES:
            raise ValueError("Named-crop question lacks public author taxonomy")
        return "yes" if crop == asked else "no"
    raise ValueError("Unregistered public PlantDoc question subtype")
