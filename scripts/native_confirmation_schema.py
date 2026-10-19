"""Uniform conservative structured scoring for new native-model confirmations."""

from __future__ import annotations

import re

from scripts.plantdoc_semantic_schema import CROP_ALIASES, health_prediction, normalize

# Full public training ontology is allowed in the parser, not selected from
# confirmation answers. Out-of-benchmark crop predictions remain wrong in direct QA.
ALIASES = {
    **CROP_ALIASES,
    "cotton": ("cotton",),
    "rice": ("rice",),
    "mango": ("mango",),
    "litchi": ("litchi", "lychee"),
    "pea": ("pea", "peas"),
    "sunflower": ("sunflower",),
    "lemon": ("lemon",),
    "guava": ("guava",),
    "orange": ("orange",),
    "papaya": ("papaya",),
    "eggplant": ("eggplant", "brinjal"),
    "cauliflower": ("cauliflower",),
    "bottle_gourd": ("bottle gourd",),
}


def parsed_crop(text):
    value = normalize(text)
    if re.search(r"\b(?:maybe|perhaps|possibly|unsure|uncertain|cannot|might)\b", value):
        return "unknown"
    found = set()
    for crop, terms in ALIASES.items():
        for term in terms:
            for m in re.finditer(r"(?<!\w)" + re.escape(normalize(term)) + r"(?!\w)", value):
                prefix = value[: m.start()]
                if re.search(r"\b(?:not|neither|no)\s+(?:from\s+)?(?:a\s+|an\s+|the\s+)?$", prefix):
                    continue
                found.add(crop)
    return next(iter(found)) if len(found) == 1 else "unknown"


def semantic_prediction(text, row):
    subtype = row["public_subtype"]
    if subtype == "health":
        return health_prediction(text)
    crop = parsed_crop(text)
    if subtype == "direct":
        return crop
    if subtype != "named":
        raise ValueError("Unknown confirmation question subtype")
    asked = row.get("asked_crop")
    if asked not in ALIASES:
        raise ValueError("Asked crop is not in the public source ontology")
    value = normalize(text)
    yes = bool(re.match(r"^yes\b", value))
    no = bool(re.match(r"^no\b", value))
    if yes:
        return "unknown" if crop != "unknown" and crop != asked else "yes"
    if no:
        return "unknown" if crop == asked else "no"
    if crop == "unknown":
        return "unknown"
    return "yes" if crop == asked else "no"
