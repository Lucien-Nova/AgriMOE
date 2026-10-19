"""Replay-protected visual-dependence diagnostic (Development only).

The diagnostic has two phases.  ``prepare`` freezes the selector identity and the
three visual conditions; ``run`` evaluates all conditions, seals every prediction
file, and only then computes scores.  It is deliberately an ablation of visual
features, not a claim about a native no-image architecture.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARMS = ("correct", "zero_visual", "wrong_visual")
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20261013


class PredictionOnlyView(torch.nn.Module):
    """Reuse resumable generation without its reference-conditioned LM forward."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.pending = None

    def forward(self, batch):
        self.pending = {'per_sample_language_loss': torch.zeros(len(batch.answers)),
                        'moe_diagnostics': None}
        return self.pending

    def generate(self, batch, **kwargs):
        predictions = self.model.generate(batch, **kwargs)
        if self.pending is None:
            raise RuntimeError('resumable evaluator did not initialize the batch')
        self.pending['moe_diagnostics'] = self.model.moe_controller.diagnostics()
        return predictions


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _get(row: Any, key: str, default: Any = None) -> Any:
    return row.get(key, default) if isinstance(row, Mapping) else getattr(row, key, default)


def _set_visual(row: Any, field: str, value: Any) -> Any:
    """Set only a visual field, retaining all question/answer semantics."""
    if isinstance(row, Mapping):
        result = dict(row)
        result[field] = value
        return result
    return replace(row, **{field: value}) if hasattr(row, "__dataclass_fields__") else _copy_set(row, field, value)


def _copy_set(row: Any, field: str, value: Any) -> Any:
    result = copy.copy(row)
    setattr(result, field, value)
    return result


def value_sha256(value: Any) -> str:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        tensor = value.detach().cpu().contiguous()
        return sha256_bytes(str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode() + tensor.numpy().tobytes())
    return sha256_json(str(value))


def semantic_fingerprint(row: Any) -> str:
    payload = {key: _get(row, key) for key in ("sample_id", "question", "answer", "label", "task", "task_category")}
    return sha256_json({key: str(value) for key, value in payload.items()})


def _stratum(row: Any) -> tuple[str, str]:
    return (str(_get(row, "dataset", "")), str(_get(row, "modality", _get(row, "task_category", ""))))


def _pair_id(row: Any) -> str:
    return str(_get(row, "pair_id", _get(row, "sample_id", "")))


def make_wrong_assignment(rows: Sequence[Any]) -> dict[str, int]:
    """Deterministic bijection within dataset/modality, forbidding identical pairs."""
    by_stratum: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        by_stratum.setdefault(_stratum(row), []).append(index)
    assignment: dict[str, int] = {}
    for indices in by_stratum.values():
        ordered = sorted(indices, key=lambda i: (str(_get(rows[i], "sample_id", i)), i))
        if len({_pair_id(rows[i]) for i in ordered}) < 2:
            raise ValueError("wrong_visual requires two distinct pair_id values per dataset/modality stratum")
        choices = {
            index: [candidate for candidate in ordered[position + 1:] + ordered[:position]
                    if _pair_id(rows[candidate]) != _pair_id(rows[index])]
            for position, index in enumerate(ordered)
        }
        owners: dict[int, int] = {}

        def match(index: int, visited: set[int]) -> bool:
            for source in choices[index]:
                if source in visited:
                    continue
                visited.add(source)
                if source not in owners or match(owners[source], visited):
                    owners[source] = index
                    return True
            return False

        if not all(match(index, set()) for index in ordered):
            raise ValueError('no different-pair image permutation exists in stratum')
        for source, index in owners.items():
            assignment[str(_get(rows[index], 'sample_id', index))] = source
    return assignment


def _visual_value(row: Any) -> tuple[str, Any]:
    for field in ("image", "image_path", "visual", "visual_tokens", "image_tokens", "pixels"):
        value = _get(row, field, None)
        if value is not None:
            return field, value
    raise ValueError("sample has no supported visual field")


def transform_stage2_sample(sample: Any, arm: str, *, source: Any | None = None) -> Any:
    """Change only Stage2 visual payload; semantic/text/sample identity stays frozen."""
    stage2 = _get(sample, "stage2")
    if stage2 is None or not hasattr(stage2, "visual_tokens"):
        raise TypeError("expected a sample with Stage2Sample visual_tokens")
    if arm == "zero_visual":
        visual = stage2.visual_tokens.new_zeros(stage2.visual_tokens.shape)
        replacement = replace(stage2, visual_tokens=visual)
    elif arm == "wrong_visual":
        if source is None:
            raise ValueError("wrong_visual needs a source sample")
        source_stage2 = _get(source, "stage2")
        if source_stage2 is None:
            raise TypeError("wrong source has no stage2")
        # Copy the complete visual token payload, not the semantic/text fields.
        replacement = replace(stage2, visual_tokens=source_stage2.visual_tokens,
                              modality_ids=source_stage2.modality_ids,
                              token_type_ids=source_stage2.token_type_ids,
                              token_wavelengths=source_stage2.token_wavelengths)
    elif arm == "correct":
        return sample
    else:
        raise ValueError(f"unknown arm: {arm}")
    return replace(sample, stage2=replacement)


def transform_sample(row: Any, arm: str, *, wrong_source: Any | None = None) -> Any:
    """Return a condition without modifying text, label, question, or answer."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    field, visual = _visual_value(row)
    if arm == "correct":
        return row
    if arm == "wrong_visual":
        if wrong_source is None:
            raise ValueError("wrong_visual needs a source visual")
        source_field, source_visual = _visual_value(wrong_source)
        if source_field != field:
            raise ValueError("wrong_visual source has a different visual field")
        return _set_visual(row, field, source_visual)
    # The model-facing zero operation is applied to tokens only.  For a prepared
    # image manifest, a sentinel is used and the evaluator converts it to zeros.
    if hasattr(visual, "new_zeros"):
        visual = visual.new_zeros(visual.shape)
    elif isinstance(visual, (list, tuple)):
        visual = type(visual)(0 for _ in visual)
    else:
        visual = {"zero_visual": True, "shape_or_source": str(visual)}
    return _set_visual(row, field, visual)


def transform_visual_tokens(tokens: Any, safe_mask: Any, *, zero: bool) -> tuple[Any, Any]:
    """Zero visual tokens while preserving the supplied safety/attention mask."""
    if not zero:
        return tokens, safe_mask
    if hasattr(tokens, "new_zeros"):
        return tokens.new_zeros(tokens.shape), safe_mask
    if isinstance(tokens, list):
        return [0 for _ in tokens], safe_mask
    if isinstance(tokens, tuple):
        return tuple(0 for _ in tokens), safe_mask
    raise TypeError("visual tokens must support new_zeros, list, or tuple")


def freeze_identity(rows: Sequence[Any], *, config_sha256: str) -> dict[str, Any]:
    records = []
    for row in rows:
        records.append({
            "sample_id": str(_get(row, "sample_id")),
            "dataset": str(_get(row, "dataset", "")),
            "modality": str(_get(row, "modality", _get(row, "task_category", ""))),
            "task": str(_get(row, "task", _get(row, "task_category", ""))),
            "pair_id": _pair_id(row),
            "semantic_sha256": semantic_fingerprint(row),
            "visual_sha256": value_sha256(_get(row, "image", _get(row, "visual_tokens", ""))),
        })
    return {"partition": "development", "count": len(records), "config_sha256": config_sha256,
            "records": records, "identity_sha256": sha256_json(records)}


def prepare_conditions(rows: Sequence[Any], *, config_sha256: str) -> dict[str, Any]:
    wrong = make_wrong_assignment(rows)
    identity = freeze_identity(rows, config_sha256=config_sha256)
    conditions: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    for record in identity["records"]:
        sid = record["sample_id"]
        for arm in ARMS:
            item = {"sample_id": sid, "semantic_sha256": record["semantic_sha256"], "arm": arm}
            if arm == "wrong_visual":
                source = rows[wrong[sid]]
                item["source_sample_id"] = str(_get(source, "sample_id"))
                item["source_pair_id"] = _pair_id(source)
                if item["source_pair_id"] == record["pair_id"]:
                    raise ValueError("wrong_visual source pair_id equals target pair_id")
            conditions[arm].append(item)
    return {"identity": identity, "conditions": conditions, "wrong_assignment": wrong,
            "transform_note": "zero_visual zeros visual tokens only; no native no-image architecture is claimed"}


def _macro(rows: Sequence[Mapping[str, Any]]) -> float:
    groups: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        task = row.get("task_category", row.get("task"))
        if task is None:
            raise ValueError("scored row has no task category")
        groups.setdefault((str(row["dataset"]), str(task)), []).append(float(row["token_f1"]))
    return sum(sum(values) / len(values) for values in groups.values()) / len(groups) if groups else 0.0


def _prediction_value(row: Mapping[str, Any]) -> str:
    for key in ("prediction", "normalized_prediction", "answer", "text"):
        if key in row:
            return " ".join(str(row[key]).split()).casefold()
    raise ValueError("prediction row has no prediction field")


def _prediction_change_ratio(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("empty or unequal paired predictions")
    if [str(row["sample_id"]) for row in left] != [str(row["sample_id"]) for row in right]:
        raise ValueError("prediction identities differ")
    return sum(_prediction_value(a) != _prediction_value(b) for a, b in zip(left, right)) / len(left)


def bootstrap_rows(raw: Sequence[Mapping[str, Any]], scored: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    predictions = {str(row["sample_id"]): row for row in raw}
    if len(predictions) != len(raw) or len({str(row['sample_id']) for row in scored}) != len(scored):
        raise ValueError("duplicate prediction identities")
    if set(predictions) != {str(row['sample_id']) for row in scored}:
        raise ValueError("scoring identities differ")
    return [dict(row, prediction=predictions[str(row["sample_id"])]["prediction"]) for row in scored]


def bootstrap_deltas(correct: Sequence[Mapping[str, Any]], no_visual: Sequence[Mapping[str, Any]], wrong: Sequence[Mapping[str, Any]], *, repeats: int = BOOTSTRAP_REPEATS, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    import random
    maps = [{str(row["sample_id"]): row for row in rows} for rows in (correct, no_visual, wrong)]
    if any(len(mapping) != len(rows) for mapping, rows in zip(maps, (correct, no_visual, wrong))):
        raise ValueError("duplicate prediction identities")
    ids = set(maps[0])
    if any(set(mapping) != ids for mapping in maps[1:]):
        raise ValueError("all arms must have identical prediction identities")
    by_stratum: dict[tuple[str, str], list[str]] = {}
    for row in correct:
        task = row.get("task_category", row.get("task"))
        if task is None:
            raise ValueError("missing bootstrap task category")
        by_stratum.setdefault((str(row["dataset"]), str(task)), []).append(str(row["sample_id"]))
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {"correct_minus_no_visual": [], "correct_minus_wrong_visual": []}
    ratio_draws: dict[str, list[float]] = {"correct_to_no_visual": [], "correct_to_wrong_visual": []}
    for _ in range(repeats):
        sampled_ids = [rng.choice(group) for group in by_stratum.values() for _ in group]
        sampled = [[mapping[sid] for sid in sampled_ids] for mapping in maps]
        draws["correct_minus_no_visual"].append(_macro(sampled[0]) - _macro(sampled[1]))
        draws["correct_minus_wrong_visual"].append(_macro(sampled[0]) - _macro(sampled[2]))
        ratio_draws["correct_to_no_visual"].append(_prediction_change_ratio(sampled[0], sampled[1]))
        ratio_draws["correct_to_wrong_visual"].append(_prediction_change_ratio(sampled[0], sampled[2]))
    result = {}
    for name, values in draws.items():
        values.sort()
        other = no_visual if "no_visual" in name else wrong
        ratio_name = "correct_to_no_visual" if "no_visual" in name else "correct_to_wrong_visual"
        ratios = sorted(ratio_draws[ratio_name])
        result[name] = {"estimate": _macro(correct) - _macro(other),
                        "ci95": [values[int(0.025 * repeats)], values[int(0.975 * repeats) - 1]],
                        "change_ratio": _prediction_change_ratio(correct, other),
                        "change_ratio_ci95": [ratios[int(0.025 * repeats)], ratios[int(0.975 * repeats) - 1]]}
    return {"repeats": repeats, "seed": seed, "strata": ["dataset", "task_category"], "comparisons": result}


def require_gpu_capacity(config: Mapping[str, Any]) -> None:
    resource = config["resource"]
    expected_uuid = "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25"
    if resource.get("gpu_uuid") != expected_uuid or resource.get("physical_gpu") != 1:
        raise ValueError("run is restricted to the registered GPU 1 UUID")
    if float(resource.get("memory_fraction", 0.0)) != 0.70 or int(resource.get("minimum_free_memory_mib", 0)) < 30000:
        raise ValueError("registered resource contract requires memory_fraction=.70 and free>=30000 MiB")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_uuid:
        raise ValueError("CUDA_VISIBLE_DEVICES must be the registered GPU1 UUID")
    gpu_rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                                        "--format=csv,noheader,nounits"], text=True).splitlines()
    matching = [line.split(",") for line in gpu_rows
                if len(line.split(",")) == 3 and line.split(",")[1].strip() == expected_uuid]
    if len(matching) != 1 or int(matching[0][0].strip()) != 1:
        raise ValueError("registered UUID is not mapped to physical GPU index 1")
    if int(float(matching[0][2])) < int(resource["minimum_free_memory_mib"]):
        raise ValueError("registered GPU has less than 30000 MiB free")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits", "--id=1"], text=True)
    if [line.strip() for line in apps.splitlines() if line.strip()]:
        raise ValueError("GPU1 has compute applications before model/context creation")


def checked_spec(spec: Mapping[str, Any], *, label: str) -> Path:
    path = (ROOT / str(spec["path"])).resolve()
    expected = str(spec["sha256"])
    if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
        raise ValueError(f"{label} path/SHA-256 check failed: {path}")
    return path


MINIMAL_CONFIG_SCHEMA = {
    "registration": {"path": "configs/development/agrimoe_diagnostics_20261012_v1.json", "sha256": "<total-registration-sha256>"},
    "run_config": {"path": "configs/development/<epoch1-parent-run-config>.json", "sha256": "<sha256>"},
    "checkpoint": {"path": "outputs/<epoch1-parent>/checkpoint.pt", "sha256": "<sha256>"},
    "output_dir": "outputs/agrimoe_visual_dependence_20261012_v1",
    "resource": {"physical_gpu": 1, "gpu_uuid": "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25", "memory_fraction": 0.70, "minimum_free_memory_mib": 30000},
    "batch_size": 2,
}


def load_development_rows() -> tuple[list[Any], list[dict[str, Any]], list[Any]]:
    from scripts.evaluate_agrimoe_replay_protected_dev import select_cohort
    samples, metadata, contracts, _audit = select_cohort()
    if len(samples) != 104 or any(str(_get(item, "split", "development")).lower() not in {"development", "dev"} for item in metadata):
        raise ValueError("select_cohort did not return the fixed 104 Development partition")
    return list(samples), list(metadata), list(contracts)


def load_registered_cohort(config: Mapping[str, Any]):
    if 'cohort_amendment' not in config:
        return load_development_rows()
    amendment = json.loads(checked_spec(config['cohort_amendment'], label='cohort amendment').read_text())
    if amendment['science_registration'] != config['registration'] or amendment['updates'] != 0:
        raise ValueError('cohort amendment science registration drift')
    source = torch.load(checked_spec(amendment['source_cohort'], label='source cohort'), map_location='cpu', weights_only=False)
    preflight = json.loads(checked_spec(amendment['preflight'], label='cohort preflight').read_text())
    ids = [str(sample.stage2.sample_id) for sample in source['samples']]
    if len(ids) != amendment['source_sample_count'] or sha256_bytes('\n'.join(ids).encode()) != amendment['source_ordered_ids_sha256']:
        raise ValueError('source Development cohort drift')
    eligible = {sid for row in preflight['strata'] if row['eligible_for_bijective_wrong_image'] for sid in row['sample_ids']}
    indices = [i for i, sid in enumerate(ids) if sid in eligible]
    selected_ids = [ids[i] for i in indices]
    if selected_ids != amendment['ordered_sample_ids'] or len(indices) != amendment['sample_count'] or sha256_bytes('\n'.join(selected_ids).encode()) != amendment['ordered_ids_sha256']:
        raise ValueError('cohort amendment selection drift')
    return tuple([source[key][i] for i in indices] for key in ('samples', 'metadata', 'contracts'))


def prepare(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    samples, metadata, _contracts = load_registered_cohort(config)
    output = ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    source_pack = output / 'source_cohort.pt'
    if source_pack.exists():
        raise ValueError('refusing to overwrite source cohort pack')
    torch.save({'samples': samples, 'metadata': metadata, 'contracts': _contracts}, source_pack)
    # Metadata is intentionally not used to replace sample text/answers.
    rows = []
    for sample, meta, contract in zip(samples, metadata, _contracts):
        stage2 = sample.stage2
        modalities = sorted({str(value) for value in stage2.modality_ids.unique().tolist()})
        task = str(_get(contract, "task_category", _get(contract, "task", "")))
        rows.append({"sample_id": str(stage2.sample_id),
                     "dataset": str(meta.get("dataset", "")),
                     "modality": "|".join(modalities), "task": task,
                     "pair_id": str(stage2.pair_id or meta.get("pair_id", stage2.sample_id)),
                     "question": _get(sample, "question", ""),
                     "answer": _get(sample, "answer", _get(sample, "label", "")),
                     "image": stage2.visual_tokens})
    from collections import Counter
    strata = {}
    for row in rows:
        strata.setdefault(_stratum(row), []).append(row)
    eligibility = []
    for key, group in sorted(strata.items()):
        counts = Counter(_pair_id(row) for row in group)
        eligible = len(counts) >= 2 and max(counts.values()) * 2 <= len(group)
        eligibility.append({'dataset': key[0], 'modality': key[1], 'sample_count': len(group),
                            'distinct_pairs': len(counts), 'maximum_pair_count': max(counts.values()),
                            'eligible_for_bijective_wrong_image': eligible,
                            'sample_ids': [str(row['sample_id']) for row in group]})
    atomic_json(output / 'cohort_preflight.json', {'status': 'PREFLIGHT_ONLY_NO_FORWARDS',
                'source_pack_sha256': sha256_file(source_pack), 'strata': eligibility,
                'eligible_sample_count': sum(row['sample_count'] for row in eligibility if row['eligible_for_bijective_wrong_image']),
                'source_identity': freeze_identity(rows, config_sha256=sha256_file(config_path)),
                'model_forwards': 0, 'optimizer_updates': 0})
    artifact = prepare_conditions(rows, config_sha256=sha256_file(config_path))
    atomic_json(output / "prepare.json", artifact)
    return artifact


@torch.no_grad()
def run(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    registration = checked_spec(config["registration"], label="total registration")
    registration_sha = sha256_file(registration)
    if config.get("registration", {}).get("sha256") != registration_sha:
        raise ValueError("total registration SHA mismatch")
    require_gpu_capacity(config)
    output = ROOT / config["output_dir"]
    if (output / "result.json").exists():
        raise ValueError("refusing to overwrite result.json")
    prepared_path = output / "prepare.json"
    if not prepared_path.is_file():
        raise FileNotFoundError("run requires CPU prepare.json")
    prepared = json.loads(prepared_path.read_text())
    if prepared['identity']['config_sha256'] != sha256_file(config_path):
        raise ValueError('prepared configuration changed')
    samples, metadata, contracts = load_registered_cohort(config)
    if prepared["identity"]["count"] != len(samples):
        raise ValueError("run requires the registered Development cohort")
    wrong_rows = []
    for sample, meta, contract in zip(samples, metadata, contracts):
        modalities = sorted({str(value) for value in sample.stage2.modality_ids.unique().tolist()})
        wrong_rows.append({"sample_id": sample.stage2.sample_id, "dataset": str(meta.get("dataset", "")),
                           "modality": "|".join(modalities),
                           "task": str(_get(contract, "task_category", _get(contract, "task", ""))),
                           "pair_id": str(sample.stage2.pair_id or sample.stage2.sample_id)})
    wrong = make_wrong_assignment(wrong_rows)
    fresh_rows = [dict(row, question=sample.question, answer=sample.answer, image=sample.stage2.visual_tokens)
                  for row, sample in zip(wrong_rows, samples)]
    if freeze_identity(fresh_rows, config_sha256=sha256_file(config_path)) != prepared['identity']:
        raise ValueError('prepared sample/visual identity changed')
    if wrong != prepared['wrong_assignment']:
        raise ValueError('wrong-image assignment changed')
    run_cfg = json.loads(checked_spec(config["run_config"], label="parent run_config").read_text())
    checkpoint_path = checked_spec(config["checkpoint"], label="epoch1 parent checkpoint")
    # Match the canonical evaluator's restore path: same 3B parent, route restore,
    # canonical eval capacity, and generation repair; no loss/optimizer path.
    package = sys.modules.get("scripts")
    if package is None or str(ROOT / "scripts") not in getattr(package, "__path__", []):
        package = types.ModuleType("scripts")
        package.__path__ = [str(ROOT / "scripts")]
        sys.modules["scripts"] = package
    from agrimoe.data import ConceptVocabulary
    from scripts import evaluate_agrimoe_canonical_contract_dev as canonical
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
    from scripts import evaluate_agrimoe_balanced_expansion_dev as balanced
    from scripts import tune_agrimoe_public_routes_dev as routes
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.run_agrimoe_track_b import build_model
    from scripts.tune_agrimoe_balanced_expansion_dev import compatible_task_sample
    vocabulary = ConceptVocabulary.load(ROOT / routes.FILES["concept_vocabulary"])
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(float(config["resource"].get("memory_fraction", 0.70)), device=device)
    base_samples = [compatible_task_sample(sanitize_sample(sample, format_question=False)) for sample in samples]
    transformed = {}
    for arm in ARMS:
        arm_samples = []
        for index, sample in enumerate(base_samples):
            if arm == "wrong_visual":
                arm_samples.append(transform_stage2_sample(sample, arm, source=base_samples[wrong[str(sample.stage2.sample_id)]]))
            else:
                arm_samples.append(transform_stage2_sample(sample, arm))
        transformed[arm] = arm_samples
    prediction_rows: dict[str, list[dict[str, Any]]] = {}
    routing: dict[str, Any] = {}
    for arm in ARMS:
        model = build_model(argparse.Namespace(qwen_model=Path(run_cfg["qwen_model"]),
                                                query_config=Path(run_cfg["query_config"]),
                                                moe_config=Path(run_cfg["moe_config"])), vocabulary, device)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        routes._load_parent_and_restore(model, payload)
        routes._replace_route_config(model, public=False)
        canonical.set_eval_capacity_factor(model, "token_moe")
        model.requires_grad_(False).eval()
        install_generation_repair(model)
        identity = tri.answer_evaluation_identity(protocol_sha256=registration_sha, label=arm,
            model_sha256=sha256_file(checkpoint_path), samples=transformed[arm], metadata=metadata,
            contracts=contracts, batch_size=int(config.get("batch_size", 2)))
        prediction_view = PredictionOnlyView(model)
        rows, arm_routing, _progress = tri.resumable_evaluate(
            prediction_view, transformed[arm], metadata, contracts, vocabulary, device,
            int(config.get("batch_size", 2)), progress_path=output / f"{arm}.progress.pt",
            identity=identity, checkpoint_interval_batches=1, seed=20260920)
        for row in rows:
            row['matched_language_loss'] = None
        prediction_rows[arm] = rows
        routing[arm] = arm_routing
        del prediction_view, model, payload
        torch.cuda.empty_cache()
    # Seal all three forward outputs before importing/performing any score aggregation.
    seals = {}
    for arm in ARMS:
        path = output / f"{arm}.predictions.json"
        atomic_json(path, prediction_rows[arm])
        seals[arm] = {"path": str(path), "sha256": sha256_file(path), "count": len(prediction_rows[arm])}
    atomic_json(output / 'prediction_seal.json', {'status': 'THREE_ARMS_SEALED', 'arms': seals,
                'answer_scoring_performed_before_seal': False, 'reference_conditioned_lm_forwards': 0})
    metrics = {arm: common.grouped_metrics(prediction_rows[arm]) for arm in ARMS}
    summaries = {arm: balanced.token_summary(metrics[arm]["overall"]["per_sample"]) for arm in ARMS}
    paired_rows = {arm: bootstrap_rows(prediction_rows[arm], metrics[arm]['overall']['per_sample']) for arm in ARMS}
    result = {"status": "COMPLETE", "sample_count": len(samples), "registration_sha256": registration_sha,
              'cohort_amendment': config.get('cohort_amendment'),
              "prediction_seals": seals, "metrics": summaries, "routing": routing,
              'reference_conditioned_lm_forwards': 0, 'optimizer_updates': 0,
              'routing_caveat': 'Routing diagnostics refer to the final generation step, not teacher-forced answer tokens.',
              "bootstrap": bootstrap_deltas(paired_rows['correct'], paired_rows['zero_visual'], paired_rows['wrong_visual']),
              "interpretation": "visual-feature ablation only; not a native no-image architecture"}
    atomic_json(output / "result.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args(argv)
    output = prepare(args.config) if args.mode == "prepare" else run(args.config)
    print(json.dumps({"status": output.get("status", "PREPARED"), "output_dir": str(output.get("output_dir", ""))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
