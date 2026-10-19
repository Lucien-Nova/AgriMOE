"""Deterministic prompts, parsers, metrics, and statistics for formal VLM comparisons."""

from __future__ import annotations

import html
import math
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

COMMON_SYSTEM_PROMPT = (
    "Use the visual evidence and the question to answer accurately. Follow the requested "
    "answer format. Do not add an explanation unless the question asks for one."
)

_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_ARTICLES = {"a", "an", "the"}
_TOKEN_PATTERN = re.compile(r"[\w]+(?:[-'][\w]+)*|[-+]?\d+(?:\.\d+)?%?", re.UNICODE)


@dataclass(frozen=True)
class FormalPrompt:
    """One model-independent semantic prompt and its deterministic answer schema."""

    system: str
    user: str
    answer_mode: str
    max_new_tokens: int
    valid_letters: tuple[str, ...] = ()
    options: tuple[str, ...] = ()


def normalize_vqa_answer(value: Any) -> str:
    """Normalize text without using a reference answer or semantic similarity."""

    text = unicodedata.normalize("NFKC", html.unescape(str(value or ""))).casefold()
    tokens = _TOKEN_PATTERN.findall(text)
    normalized = []
    for token in tokens:
        if token in _ARTICLES:
            continue
        normalized.append(_NUMBER_WORDS.get(token, token))
    return " ".join(normalized)


def build_formal_prompt(
    question: str,
    *,
    answer_mode: str,
    options: Sequence[str] = (),
    valid_letters: Sequence[str] = (),
    image_layout: str | None = None,
) -> FormalPrompt:
    """Build the shared semantic prompt before applying a model's native chat template."""

    question = str(question).strip()
    if not question:
        raise ValueError("formal question must be non-empty")
    if answer_mode not in {
        "choice",
        "multi_choice",
        "short",
        "numeric",
        "numeric_range",
        "bbox",
        "generation",
    }:
        raise ValueError(f"unsupported formal answer mode: {answer_mode}")

    parts = [question]
    if image_layout:
        parts.append(str(image_layout).strip())
    letters = tuple(str(letter).strip().upper() for letter in valid_letters)
    clean_options = tuple(str(option).strip() for option in options)
    if answer_mode in {"choice", "multi_choice"}:
        if not clean_options or len(clean_options) != len(letters):
            raise ValueError("choice prompts require matching options and valid letters")
        parts.append(
            "Options:\n"
            + "\n".join(
                f"{letter}. {option}" for letter, option in zip(letters, clean_options)
            )
        )
        if answer_mode == "choice":
            parts.append("Answer with only one uppercase option letter.")
            max_new_tokens = 4
        else:
            parts.append(
                "Answer with only all correct uppercase option letters, separated by commas."
            )
            max_new_tokens = 16
    elif answer_mode == "numeric":
        parts.append("Answer with only the number and its unit when a unit is required.")
        max_new_tokens = 16
    elif answer_mode == "numeric_range":
        parts.append("Answer with only the percentage range in lower%-upper% format.")
        max_new_tokens = 16
    elif answer_mode == "short":
        parts.append("Answer with only the shortest correct phrase.")
        max_new_tokens = 32
    elif answer_mode == "bbox":
        parts.append(
            "Answer with only [xmin, ymin, xmax, ymax] using normalized coordinates."
        )
        max_new_tokens = 32
    else:
        parts.append("Answer concisely in English and include only information asked for.")
        max_new_tokens = 96
    return FormalPrompt(
        system=COMMON_SYSTEM_PROMPT,
        user="\n\n".join(parts),
        answer_mode=answer_mode,
        max_new_tokens=max_new_tokens,
        valid_letters=letters,
        options=clean_options,
    )


def parse_choice_answer(
    prediction: str,
    *,
    valid_letters: Sequence[str],
    options: Sequence[str] = (),
) -> str:
    """Extract one valid option letter; unparseable outputs remain empty and score zero."""

    letters = tuple(str(letter).strip().upper() for letter in valid_letters)
    if not letters:
        raise ValueError("valid_letters must be non-empty")
    normalized = normalize_vqa_answer(prediction)
    raw = unicodedata.normalize("NFKC", str(prediction or "")).strip().upper()
    if raw in letters:
        return raw
    escaped = "|".join(re.escape(letter) for letter in letters)
    patterns = (
        rf"^\s*[\(\[]?({escaped})[\)\].,:;\s]*$",
        rf"^\s*(?:OPTION|ANSWER|CHOICE)\s*(?:IS|:|-)?\s*[\(\[]?({escaped})\b",
        rf"^\s*[\(\[]({escaped})[\)\]]",
        rf"^\s*({escaped})[\).,:;\s]",
    )
    for pattern in patterns:
        match = re.search(pattern, raw)
        if match:
            return match.group(1)
    if options and len(options) == len(letters):
        for letter, option in zip(letters, options):
            if normalized == normalize_vqa_answer(option):
                return letter
    return ""


def parse_multi_choice_answer(
    prediction: str,
    *,
    valid_letters: Sequence[str],
) -> str:
    """Extract an unordered option set and return it in registered option order."""

    letters = tuple(str(letter).strip().upper() for letter in valid_letters)
    if not letters:
        raise ValueError("valid_letters must be non-empty")
    raw = unicodedata.normalize("NFKC", str(prediction or "")).strip().upper()
    escaped = "|".join(re.escape(letter) for letter in letters)
    selected = re.findall(rf"(?<![A-Z])({escaped})(?![A-Z])", raw)
    if not selected:
        return ""

    # Only format words are permitted around option letters. This prevents arbitrary prose
    # containing an isolated valid letter from being accepted as a formal answer.
    remainder = re.sub(rf"(?<![A-Z])(?:{escaped})(?![A-Z])", " ", raw)
    remainder = re.sub(r"[\[\](){}'\".,;:/+&|-]", " ", remainder)
    remainder = re.sub(
        r"\b(?:ANSWER|ANSWERS|OPTION|OPTIONS|CHOICE|CHOICES|IS|ARE|AND|THE)\b",
        " ",
        remainder,
    )
    if remainder.strip():
        return ""
    selected_set = set(selected)
    return ",".join(letter for letter in letters if letter in selected_set)


def parse_numeric_answer(prediction: str) -> str:
    """Extract the first explicit numeric value without reference-conditioned rounding."""

    text = unicodedata.normalize("NFKC", str(prediction or "")).casefold()
    match = re.search(r"[-+]?\d+(?:\.\d+)?(?:\s*%)?", text)
    if not match:
        word_pattern = r"\b(" + "|".join(_NUMBER_WORDS) + r")\b"
        word_match = re.search(word_pattern, text)
        return _NUMBER_WORDS[word_match.group(1)] if word_match else ""
    return re.sub(r"\s+", "", match.group(0))


def parse_numeric_range_answer(prediction: str) -> str:
    """Parse one percentage interval without collapsing it to its lower endpoint."""

    raw = unicodedata.normalize("NFKC", str(prediction or "")).strip().casefold()
    raw = raw.replace("–", "-").replace("—", "-")
    match = re.fullmatch(
        r"(?:between\s+)?([-+]?\d+(?:\.\d+)?)\s*%?\s*"
        r"(?:-|to|and)\s*([-+]?\d+(?:\.\d+)?)\s*%?",
        raw,
    )
    if not match:
        return ""
    lower, upper = (float(value) for value in match.groups())
    if not (0.0 <= lower <= upper <= 100.0):
        return ""

    def canonical(value: float) -> str:
        return str(int(value)) if value.is_integer() else format(value, "g")

    return f"{canonical(lower)}%-{canonical(upper)}%"


def parse_bbox_answer(prediction: str) -> tuple[float, float, float, float] | tuple[()]:
    """Parse exactly four normalized coordinates without reference-conditioned repair."""

    raw = unicodedata.normalize("NFKC", str(prediction or "")).strip()
    number_pattern = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    values = re.findall(number_pattern, raw)
    if len(values) != 4:
        return ()
    remainder = re.sub(number_pattern, " ", raw)
    if re.sub(r"[\[\](){},;\s]", "", remainder):
        return ()
    coordinates = tuple(float(value) for value in values)
    xmin, ymin, xmax, ymax = coordinates
    if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
        return ()
    return coordinates


def bbox_iou(
    prediction: Sequence[float], reference: Sequence[float]
) -> float:
    """Compute IoU for two validated normalized XYXY boxes."""

    if len(prediction) != 4 or len(reference) != 4:
        return 0.0
    pred_xmin, pred_ymin, pred_xmax, pred_ymax = map(float, prediction)
    ref_xmin, ref_ymin, ref_xmax, ref_ymax = map(float, reference)
    intersection_width = max(0.0, min(pred_xmax, ref_xmax) - max(pred_xmin, ref_xmin))
    intersection_height = max(0.0, min(pred_ymax, ref_ymax) - max(pred_ymin, ref_ymin))
    intersection = intersection_width * intersection_height
    pred_area = max(0.0, pred_xmax - pred_xmin) * max(0.0, pred_ymax - pred_ymin)
    ref_area = max(0.0, ref_xmax - ref_xmin) * max(0.0, ref_ymax - ref_ymin)
    union = pred_area + ref_area - intersection
    return intersection / union if union > 0 else 0.0


def parse_prediction(
    prediction: str,
    *,
    answer_mode: str,
    valid_letters: Sequence[str] = (),
    options: Sequence[str] = (),
) -> str:
    """Parse a prediction under the predeclared answer mode."""

    if answer_mode == "choice":
        return parse_choice_answer(
            prediction,
            valid_letters=valid_letters,
            options=options,
        )
    if answer_mode == "multi_choice":
        return parse_multi_choice_answer(prediction, valid_letters=valid_letters)
    if answer_mode == "numeric":
        return parse_numeric_answer(prediction)
    if answer_mode == "numeric_range":
        return parse_numeric_range_answer(prediction)
    if answer_mode == "bbox":
        return parse_bbox_answer(prediction)
    if answer_mode in {"short", "generation"}:
        return normalize_vqa_answer(prediction)
    raise ValueError(f"unsupported formal answer mode: {answer_mode}")


def token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-token F1 after the frozen VQA normalization."""

    prediction_tokens = normalize_vqa_answer(prediction).split()
    reference_tokens = normalize_vqa_answer(reference).split()
    if not prediction_tokens or not reference_tokens:
        return float(prediction_tokens == reference_tokens and bool(reference_tokens))
    prediction_counts = defaultdict(int)
    reference_counts = defaultdict(int)
    for token in prediction_tokens:
        prediction_counts[token] += 1
    for token in reference_tokens:
        reference_counts[token] += 1
    overlap = sum(
        min(count, reference_counts[token]) for token, count in prediction_counts.items()
    )
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2.0 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Compute deterministic token-level ROUGE-L F1."""

    first = normalize_vqa_answer(prediction).split()
    second = normalize_vqa_answer(reference).split()
    if not first or not second:
        return 0.0
    previous = [0] * (len(second) + 1)
    for token in first:
        current = [0]
        for index, target in enumerate(second, start=1):
            current.append(
                previous[index - 1] + 1
                if token == target
                else max(previous[index], current[-1])
            )
        previous = current
    overlap = previous[-1]
    precision = overlap / len(first)
    recall = overlap / len(second)
    return 2.0 * precision * recall / max(precision + recall, 1e-12)


def corpus_bleu_4(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Return SacreBLEU BLEU-4 on its conventional 0--100 scale."""

    if len(predictions) != len(references) or not predictions:
        raise ValueError("BLEU requires matching non-empty predictions and references")
    from sacrebleu.metrics import BLEU

    return float(
        BLEU(max_ngram_order=4, effective_order=True).corpus_score(
            list(predictions),
            [list(references)],
        ).score
    )


def corpus_meteor(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    nltk_data_root: str,
) -> float:
    """Return mean single-reference NLTK METEOR with frozen WordNet resources."""

    if len(predictions) != len(references) or not predictions:
        raise ValueError("METEOR requires matching non-empty predictions and references")
    import nltk
    from nltk.translate.meteor_score import single_meteor_score

    root_path = Path(nltk_data_root).expanduser().resolve()
    for name in ("wordnet.zip", "omw-1.4.zip"):
        archive = root_path / "corpora" / name
        if not zipfile.is_zipfile(archive):
            raise ValueError(f"invalid frozen NLTK resource: {archive}")
    if not (root_path / "corpora/wordnet/data.noun").is_file():
        raise ValueError("frozen WordNet archive has not been extracted")
    if not (root_path / "corpora/omw-1.4").is_dir():
        raise ValueError("frozen OMW archive has not been extracted")
    # Restrict lookup to the registered resources; a user's global NLTK cache must not change
    # the formal score or break an otherwise valid run.
    nltk.data.path[:] = [str(root_path)]
    values = []
    for prediction, reference in zip(predictions, references):
        prediction_tokens = normalize_vqa_answer(prediction).split()
        reference_tokens = normalize_vqa_answer(reference).split()
        if not prediction_tokens or not reference_tokens:
            values.append(0.0)
            continue
        values.append(single_meteor_score(reference_tokens, prediction_tokens))
    return float(np.mean(values))


def _ngram_counts(text: str, maximum_order: int = 4) -> Counter[tuple[str, ...]]:
    tokens = normalize_vqa_answer(text).split()
    return Counter(
        tuple(tokens[start : start + order])
        for order in range(1, maximum_order + 1)
        for start in range(0, len(tokens) - order + 1)
    )


def cider_d(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    sigma: float = 6.0,
) -> dict[str, Any]:
    """Compute standard single-reference CIDEr-D and return corpus/per-sample scores."""

    if len(predictions) != len(references) or not predictions:
        raise ValueError("CIDEr-D requires matching non-empty predictions and references")
    if sigma <= 0:
        raise ValueError("CIDEr-D sigma must be positive")
    prediction_counts = [_ngram_counts(text) for text in predictions]
    reference_counts = [_ngram_counts(text) for text in references]
    document_frequency: Counter[tuple[str, ...]] = Counter()
    for counts in reference_counts:
        document_frequency.update(counts.keys())
    reference_log_count = math.log(max(1, len(reference_counts)))

    def vectorize(
        counts: Counter[tuple[str, ...]],
    ) -> tuple[list[dict[tuple[str, ...], float]], list[float], int]:
        vectors: list[dict[tuple[str, ...], float]] = [defaultdict(float) for _ in range(4)]
        squared_norms = [0.0] * 4
        length = 0
        for ngram, term_frequency in counts.items():
            order_index = len(ngram) - 1
            inverse_document_frequency = reference_log_count - math.log(
                max(1.0, float(document_frequency[ngram]))
            )
            value = float(term_frequency) * inverse_document_frequency
            vectors[order_index][ngram] = value
            squared_norms[order_index] += value * value
            if order_index == 1:
                length += term_frequency
        return vectors, [math.sqrt(value) for value in squared_norms], length

    scores = []
    for prediction, reference in zip(prediction_counts, reference_counts):
        prediction_vector, prediction_norm, prediction_length = vectorize(prediction)
        reference_vector, reference_norm, reference_length = vectorize(reference)
        penalty = math.exp(
            -((prediction_length - reference_length) ** 2) / (2.0 * sigma * sigma)
        )
        order_scores = []
        for order_index in range(4):
            numerator = sum(
                min(value, reference_vector[order_index].get(ngram, 0.0))
                * reference_vector[order_index].get(ngram, 0.0)
                for ngram, value in prediction_vector[order_index].items()
            )
            denominator = prediction_norm[order_index] * reference_norm[order_index]
            order_scores.append((numerator / denominator if denominator else 0.0) * penalty)
        scores.append(10.0 * float(np.mean(order_scores)))
    return {"score": float(np.mean(scores)), "per_sample": scores, "sigma": sigma}


def bertscore_f1(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    model_path: str,
    device: str,
    batch_size: int = 32,
    max_length: int = 256,
) -> list[float]:
    """Compute unrescaled, uniform-token BERTScore F1 with a frozen local encoder."""

    if len(predictions) != len(references) or not predictions:
        raise ValueError("BERTScore requires matching non-empty predictions and references")
    if batch_size <= 0 or max_length <= 2:
        raise ValueError("invalid BERTScore batch size or maximum length")

    import torch
    import torch.nn.functional as functional
    from transformers import BertModel, BertTokenizerFast

    # Concrete BERT classes avoid AutoModel importing unrelated vision architectures whose
    # optional timm requirements conflict with the frozen DOFA-compatible environment.
    tokenizer = BertTokenizerFast.from_pretrained(model_path, local_files_only=True)
    model = BertModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(predictions), batch_size):
            prediction_batch = list(predictions[start : start + batch_size])
            reference_batch = list(references[start : start + batch_size])
            encoded_prediction = tokenizer(
                prediction_batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            encoded_reference = tokenizer(
                reference_batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            prediction_hidden = functional.normalize(
                model(**encoded_prediction).last_hidden_state.float(), dim=-1
            )
            reference_hidden = functional.normalize(
                model(**encoded_reference).last_hidden_state.float(), dim=-1
            )
            similarity = prediction_hidden @ reference_hidden.transpose(1, 2)
            prediction_mask = encoded_prediction.attention_mask.bool()
            reference_mask = encoded_reference.attention_mask.bool()
            for special_id in tokenizer.all_special_ids:
                prediction_mask &= encoded_prediction.input_ids != special_id
                reference_mask &= encoded_reference.input_ids != special_id
            similarity = similarity.masked_fill(~reference_mask[:, None], -1.0)
            precision_values = similarity.max(dim=2).values
            similarity = similarity.masked_fill(~prediction_mask[:, :, None], -1.0)
            recall_values = similarity.max(dim=1).values
            precision = (
                precision_values.masked_fill(~prediction_mask, 0.0).sum(dim=1)
                / prediction_mask.sum(dim=1).clamp_min(1)
            )
            recall = (
                recall_values.masked_fill(~reference_mask, 0.0).sum(dim=1)
                / reference_mask.sum(dim=1).clamp_min(1)
            )
            f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
            valid = prediction_mask.any(dim=1) & reference_mask.any(dim=1)
            f1 = f1.masked_fill(~valid, 0.0)
            scores.extend(float(value) for value in f1.cpu())
    return scores


def score_prediction_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score source-ordered rows and retain per-sample values for paired statistics."""

    if not rows:
        raise ValueError("formal scoring requires at least one row")
    scored = []
    seen_ids = set()
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in seen_ids:
            raise ValueError(f"duplicate formal sample_id: {sample_id}")
        seen_ids.add(sample_id)
        mode = str(row["answer_mode"])
        prediction = str(row.get("prediction", ""))
        reference = str(row.get("reference", ""))
        parsed_prediction = parse_prediction(
            prediction,
            answer_mode=mode,
            valid_letters=row.get("valid_letters", ()),
            options=row.get("options", ()),
        )
        parsed_reference = parse_prediction(
            reference,
            answer_mode=mode,
            valid_letters=row.get("valid_letters", ()),
            options=row.get("options", ()),
        )
        exact = float(bool(parsed_reference) and parsed_prediction == parsed_reference)
        box_iou = (
            bbox_iou(parsed_prediction, parsed_reference)
            if mode == "bbox" and parsed_reference
            else None
        )
        task_correct = float(box_iou >= 0.5) if box_iou is not None else exact
        scored.append(
            {
                "sample_id": sample_id,
                "dataset": str(row["dataset"]),
                "task_category": str(row["task_category"]),
                "answer_mode": mode,
                "parsed_prediction": parsed_prediction,
                "parsed_reference": parsed_reference,
                "exact_match": exact,
                "task_correct": task_correct,
                "token_f1": token_f1(prediction, reference),
                "rouge_l": rouge_l_f1(prediction, reference),
                "parse_failure": float(not parsed_prediction),
                "bbox_iou": box_iou,
            }
        )

    def aggregate(selected: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        return {
            metric: float(np.mean([float(row[metric]) for row in selected]))
            for metric in (
                "task_correct",
                "exact_match",
                "token_f1",
                "rouge_l",
                "parse_failure",
            )
        }

    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in scored:
        buckets[f"{row['dataset']}::{row['task_category']}"].append(row)
    per_task = {
        key: {"sample_count": len(selected), **aggregate(selected)}
        for key, selected in sorted(buckets.items())
    }
    bbox_rows = [row for row in scored if row["bbox_iou"] is not None]
    return {
        "sample_count": len(scored),
        "micro": aggregate(scored),
        "macro_task": {
            metric: float(np.mean([values[metric] for values in per_task.values()]))
            for metric in (
                "task_correct",
                "exact_match",
                "token_f1",
                "rouge_l",
                "parse_failure",
            )
        },
        "per_task": per_task,
        "bbox": (
            {
                "sample_count": len(bbox_rows),
                "mean_iou": float(np.mean([row["bbox_iou"] for row in bbox_rows])),
                "accuracy_iou_0_5": float(
                    np.mean([row["bbox_iou"] >= 0.5 for row in bbox_rows])
                ),
            }
            if bbox_rows
            else None
        ),
        "per_sample": scored,
    }


def paired_stratified_bootstrap(
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    repeats: int,
    seed: int,
    stratum_keys: Sequence[str] = ("dataset", "task_category"),
) -> dict[str, float]:
    """Bootstrap a macro-task paired difference using immutable sample identities."""

    if repeats <= 0:
        raise ValueError("bootstrap repeats must be positive")
    candidate = {str(row["sample_id"]): row for row in candidate_rows}
    baseline = {str(row["sample_id"]): row for row in baseline_rows}
    if candidate.keys() != baseline.keys():
        raise ValueError("paired bootstrap requires identical sample IDs")
    if not stratum_keys:
        raise ValueError("paired bootstrap requires at least one stratum key")
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for sample_id, row in candidate.items():
        try:
            key = tuple(str(row[name]) for name in stratum_keys)
        except KeyError as error:
            raise ValueError(f"paired row is missing stratum key: {error.args[0]}") from error
        other = baseline[sample_id]
        if key != tuple(str(other.get(name, "")) for name in stratum_keys):
            raise ValueError("paired rows changed stratum identity")
        strata[key].append(sample_id)
    generator = np.random.default_rng(seed)
    differences = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        task_differences = []
        for sample_ids in strata.values():
            positions = generator.integers(0, len(sample_ids), size=len(sample_ids))
            selected = [sample_ids[position] for position in positions]
            task_differences.append(
                np.mean(
                    [
                        float(candidate[sample_id][metric])
                        - float(baseline[sample_id][metric])
                        for sample_id in selected
                    ]
                )
            )
        differences[repeat] = float(np.mean(task_differences))
    observed = float(
        np.mean(
            [
                np.mean(
                    [
                        float(candidate[sample_id][metric])
                        - float(baseline[sample_id][metric])
                        for sample_id in sample_ids
                    ]
                )
                for sample_ids in strata.values()
            ]
        )
    )
    lower, upper = np.quantile(differences, [0.025, 0.975])
    p_value = min(
        1.0,
        2.0
        * min(
            (float(np.count_nonzero(differences <= 0)) + 1) / (repeats + 1),
            (float(np.count_nonzero(differences >= 0)) + 1) / (repeats + 1),
        ),
    )
    return {
        "difference": observed,
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "two_sided_p": float(p_value),
        "repeats": repeats,
        "seed": seed,
        "stratum_keys": list(stratum_keys),
    }


def exact_mcnemar_p_value(
    candidate_correct: Sequence[bool], baseline_correct: Sequence[bool]
) -> dict[str, float | int]:
    """Compute the exact two-sided McNemar test without an optional statistics package."""

    if len(candidate_correct) != len(baseline_correct) or not candidate_correct:
        raise ValueError("McNemar inputs must be matching non-empty sequences")
    candidate_only = sum(c and not b for c, b in zip(candidate_correct, baseline_correct))
    baseline_only = sum(b and not c for c, b in zip(candidate_correct, baseline_correct))
    discordant = candidate_only + baseline_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index)
            for index in range(0, min(candidate_only, baseline_only) + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    return {
        "candidate_only_correct": candidate_only,
        "baseline_only_correct": baseline_only,
        "discordant": discordant,
        "two_sided_p": float(p_value),
    }


def holm_bonferroni(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, Any]:
    """Apply Holm correction within one preregistered table/metric family."""

    if not 0 < alpha < 1 or not p_values:
        raise ValueError("Holm correction requires p-values and alpha in (0, 1)")
    ordered = sorted((float(value), str(name)) for name, value in p_values.items())
    reject = True
    result = {}
    running_adjusted = 0.0
    total = len(ordered)
    for position, (p_value, name) in enumerate(ordered):
        multiplier = total - position
        running_adjusted = max(running_adjusted, min(1.0, p_value * multiplier))
        threshold = alpha / multiplier
        reject = reject and p_value <= threshold
        result[name] = {
            "raw_p": p_value,
            "adjusted_p": running_adjusted,
            "holm_threshold": threshold,
            "reject": reject,
        }
    return result


__all__ = [
    "COMMON_SYSTEM_PROMPT",
    "FormalPrompt",
    "bertscore_f1",
    "bbox_iou",
    "build_formal_prompt",
    "cider_d",
    "corpus_bleu_4",
    "corpus_meteor",
    "exact_mcnemar_p_value",
    "holm_bonferroni",
    "normalize_vqa_answer",
    "paired_stratified_bootstrap",
    "parse_choice_answer",
    "parse_bbox_answer",
    "parse_numeric_answer",
    "parse_numeric_range_answer",
    "parse_multi_choice_answer",
    "parse_prediction",
    "rouge_l_f1",
    "score_prediction_rows",
    "token_f1",
]
