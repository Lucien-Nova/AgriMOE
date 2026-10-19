#!/usr/bin/env python3
"""CPU-only independent audit of a completed, jointly sealed Development pilot.

No runner imports, model forwards, optimizer operations, GPU calls or cache loads.
References are opened only after COMPLETE, exit 0 and all joint-seal hashes pass.
Only a new completion_audit.json is written; existing reports are never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("joint", "visual_margin")
SEALED_FILES = ("predictions.json", "checkpoint_final.pt", "updates.json",
                "optimizer_start_audit.json", "frozen_parameter_audit.json", "initial_small_checkpoint.pt")
SCOPE = {"development_only": True, "previously_consumed": True,
         "formal_test_used": False, "native_references_read": False,
         "candidate_only": True, "promote": False}
GATE = {"macro_gain_ge": .02, "paired_ci_lower_gt": 0.,
        "max_task_category_drop_ge": -.02, "micro_f1_gain_ge": 0.,
        "apply_to": ["joint_vs_visual_margin", "frozen_parent_vs_visual_margin"]}
TRAINING = {"unique_train_count": 512, "updates_per_arm": 64, "micro_batch_size": 2,
            "gradient_accumulation": 4, "effective_batch_size": 8, "exposures_per_arm": 512,
            "learning_rate": 1e-4, "weight_decay": .01, "betas": [.9, .999], "eps": 1e-8,
            "max_grad_norm": 1., "seed": 20261013, "objective": "sample-balanced",
            "stage2_auxiliary_weight": 0., "regularizer_lifecycle_fixed": True,
            "router_noise": 0., "warmup_updates": 0, "checkpoint_rule": "final_64_only"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> Any:
    def reject(value):
        raise ValueError(f"nonfinite JSON constant: {value}")
    def finite_float(value):
        number = float(value)
        require(math.isfinite(number), "nonfinite JSON number")
        return number
    return json.loads(path.read_text(), parse_constant=reject, parse_float=finite_float)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def checked(spec: dict) -> Path:
    require(isinstance(spec, dict) and {"path", "sha256"} <= set(spec), "invalid hash spec")
    require(isinstance(spec["sha256"], str) and
            re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]) is not None, "invalid SHA256")
    path = resolve(spec["path"])
    require(path.is_file() and sha256_file(path) == spec["sha256"], f"SHA256 mismatch: {path}")
    return path


def id_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def preflight(out: Path, config: dict) -> tuple[dict, dict]:
    """Fail closed before opening any scored-reference file (including old ones)."""
    require(not (out / "completion_audit.json").exists(), "completion audit already exists")
    require(not (out / "failure.json").exists(), "run has a failure artifact")
    result = read_json(out / "result.json")
    status = read_json(out / "pipeline_status.json")
    require(result.get("status") == "COMPLETE" and status.get("phase") == "COMPLETE",
            "COMPLETE required before references")
    require((out / "exit_code.txt").read_text().strip() == "0", "exit 0 required")
    require(read_json(out / "registration.json") == config, "config snapshot differs")
    seal = read_json(out / "prediction_seal.json")
    require(seal.get("sealed_before_scoring") is True and
            seal.get("schema") == "agrimoe.visual_margin.seal.v1", "joint seal required")
    require(seal.get("registration_sha256") == sha256_file(out / "registration.json"),
            "sealed registration SHA256 differs")
    expected = {f"{arm}/{name}" for arm in ARMS for name in SEALED_FILES}
    expected.update(COMMON_SEALED_FILES)
    require(set(seal.get("artifacts", {})) == expected, "incomplete joint artifact seal")
    for name, digest in seal["artifacts"].items():
        checked({"path": str(out / name), "sha256": digest})
    return result, seal


def tensor_fingerprint(state: dict, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(names):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_trace(steps: list[dict], ids: list[str], active: dict, arm: str = "joint") -> dict:
    require(len(ids) == len(set(ids)) == 512 and len(steps) == 64, "64/512 trace budget differs")
    for update, step in enumerate(steps, 1):
        validate_learning_rates(step, active, arm)
        require(step["update"] == update and step["exposures"] == update * 8 and
                step["sample_ids"] == ids[(update - 1) * 8:update * 8], "ordered Train trace differs")
        for key in ("mean_loss", "moe_loss", "preclip_global_norm"):
            require(math.isfinite(step[key]), f"nonfinite {key}")
        require(step["preclip_global_norm"] > 0, "zero global gradient")
        require(set(step["roles"]) == set(active), "gradient roles differ")
        for role, names in active.items():
            values = step["roles"][role]
            require(values["registered_tensors"] == len(names), "registered tensor count differs")
            require(0 < values["gradient_tensors"] <= len(names), "missing gradient tensors")
            require(0 < values["changed_tensors"] <= len(names), "no actual update tensors")
            for key in ("preclip_norm", "update_norm", "parameter_norm"):
                require(math.isfinite(values[key]) and values[key] >= 0, f"nonfinite/negative {key}")
            require(values["preclip_norm"] > 0 and values["update_norm"] > 0, "zero gradient/update")
    return {"updates": 64, "ordered_unique_exposures": 512,
            "finite_gradient_steps": 64, "nonzero_update_steps": 64}


def load_small_checkpoint(path: Path) -> dict:
    require(path.stat().st_size <= 128 * 1024 * 1024, "refusing large checkpoint/cache")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict) and isinstance(payload.get("trainable_model"), dict),
            "invalid small checkpoint")
    for value in payload["trainable_model"].values():
        require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and
                bool(torch.isfinite(value).all()), "invalid/nonfinite CPU checkpoint tensor")
    return payload


def validate_checkpoint(initial: dict, final: dict, start: dict, frozen_audit: dict,
                        roles: dict, arm: str) -> dict:
    require(final.get("arm") == arm and final.get("updates") == 64, "final checkpoint metadata differs")
    require(set(final["trainable_model"]) == set(initial), "checkpoint keyset differs")
    expected_roles = set(roles)
    require(set(roles) == {"bridge", "lora", "moe"}, "initial registered role topology differs")
    active = start["active_names"]
    require(start.get("arm") == arm and set(active) == expected_roles and
            all(active[role] == roles[role] and active[role] for role in active), "active roles differ")
    validate_learning_rates(start, roles, arm)
    all_names = [name for names in roles.values() for name in names]
    require(len(all_names) == len(set(all_names)) and set(all_names) == set(initial),
            "initial role keyset differs")
    active_names = {name for names in active.values() for name in names}
    frozen = start["frozen_names"]
    require(isinstance(frozen, list) and len(frozen) == len(set(frozen)) > 0 and
            not set(frozen).intersection(active_names), "full frozen/active conflict")
    require(start["fresh_optimizer_state_entries"] == 0, "optimizer moments not fresh")
    require(start["initial_small_fingerprint"] == tensor_fingerprint(initial, list(initial)),
            "initial small fingerprint differs")
    require(start["initial_small_fingerprint_scope"] == "small_checkpoint_cpu" and
            start["frozen_fingerprint_scope"] == "full_runtime_frozen", "fingerprint scope differs")
    for key in ("initial_fingerprint", "frozen_fingerprint"):
        require(re.fullmatch(r"[0-9a-f]{64}", start[key]) is not None, "invalid runtime fingerprint")
    require(start["trainable_parameter_count"] == sum(initial[n].numel() for n in active_names),
            "trainable parameter count differs")
    require(frozen_audit.get("unchanged") is True and
            frozen_audit["before"] == frozen_audit["after"] == start["frozen_fingerprint"],
            "full frozen runtime record differs")
    state = final["trainable_model"]
    changed = {role: 0 for role in active}
    for role, names in active.items():
        for name in names:
            before, after = initial[name], state[name]
            require(before.shape == after.shape and before.dtype == after.dtype and
                    bool(torch.isfinite(after).all()), "small tensor schema/finiteness differs")
            changed[role] += int(not torch.equal(before, after))
    require(all(changed.values()), "active role did not change")
    return {"small_tensor_count": len(initial), "changed_active_tensors": changed,
            "initial_small_fingerprint_cpu": tensor_fingerprint(initial, list(initial)),
            "full_frozen_tensor_count_runtime": len(frozen),
            "full_base_independently_verified": False}


GROUP_LEARNING_RATES = {
    "joint": {"bridge": 1e-4, "lora": 1e-4, "moe": 1e-4},
    "visual_margin": {"bridge": 1e-4, "lora": 1e-4, "moe": 1e-4},
}


def validate_learning_rates(start: dict, roles: dict, arm: str) -> dict:
    require(arm in ARMS, "unknown arm")
    expected = {role: GROUP_LEARNING_RATES[arm][role] for role in roles}
    require(start.get("group_learning_rates") == expected, "exact group learning rates differ")
    return expected


# Import only the CPU auditor, never the training runner or its model/data imports.
_helper_spec = importlib.util.spec_from_file_location(
    "connector_cpu_audit", ROOT / "scripts" / "audit_agrimoe_connector_alignment_v1.py")
_helpers = importlib.util.module_from_spec(_helper_spec)
_helper_spec.loader.exec_module(_helpers)
answer_token_f1 = _helpers.answer_token_f1
normalized_exact_match = _helpers.normalized_exact_match
validate_rows = _helpers.validate_rows
metrics = _helpers.metrics
compare = _helpers.compare
gate = _helpers.gate
assert_same = _helpers.assert_same


def verify_input_hashes(prepared: dict, out: Path) -> dict:
    inputs = prepared.get("inputs_sha256")
    require(isinstance(inputs, dict) and bool(inputs), "registered input hashes required")
    for name, digest in inputs.items():
        path = checked({"path": name, "sha256": digest}).resolve()
        require(not path.is_relative_to(out.resolve()), "registered input inside output")
    return inputs


def require_registered_inputs(inputs: dict, *registrations: dict) -> None:
    """Check registration coverage without following JSON assets into answers/caches."""
    def visit(value):
        if isinstance(value, dict):
            if {"path", "sha256"} <= set(value):
                name = str(resolve(value["path"]).resolve())
                require(inputs.get(name) == value["sha256"], "input registration coverage differs")
            else:
                for item in value.values():
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    for registration in registrations:
        visit(registration)


def verify_runtime_manifest(prepared, inputs):
    records = prepared["runtime_manifest"]
    expected = {str(path.resolve()) for directory in ("scripts", "agrimoe", "tests")
                for path in (ROOT / directory).rglob("*.py")}
    require(isinstance(records, list) and
            len(records) == len(expected) and {r["path"] for r in records} == expected,
            "runtime code inventory differs")
    for record in records:
        path = checked(record)
        require(path.stat().st_size == record["size"] and
                inputs.get(str(path.resolve())) == record["sha256"], "runtime code freeze differs")


def verify_paper_evidence(config: dict) -> list[dict]:
    manifests = config.get("paper_evidence_manifests")
    require(isinstance(manifests, list) and len(manifests) == 4,
            "four pinned paper evidence manifests required")
    records = []
    counts = []
    for manifest in manifests:
        artifacts = read_json(checked(manifest))["artifacts"]
        counts.append(len(artifacts))
        require(len({resolve(s["path"]).resolve() for s in artifacts}) == len(artifacts),
                "duplicate paper evidence paths")
        for spec in artifacts:
            checked(spec)  # Hash only: never parse Native/Test or old paper answer assets.
        records.extend(artifacts)
    require(sorted(counts) == [32, 37, 39, 56], "paper evidence32/37/39/56 counts differ")
    return records


SCHEMA = "agrimoe.visual_margin.v1"
MARGIN_CONTRACT = {"task_id": 1, "margin": .1, "coefficient": .1,
                   "wrong_regularizer_weight": 0.0}
ENTITY_CONTRACT = {
    "filter_tokens": ["this", "is", "a", "an", "it", "leaf", "leaves", "plant",
                      "plants", "no", "yes", "the", "of", "image", "shows"],
    "max_tokens": 12,
    "tokenization": "NFKC_casefold_unicode_word_tokens",
    "signature_rule": "nonempty_token_set_after_filter; donor_signature_disjoint",
    "donor_rule": "same_dataset_task1_different_pair_visual_sha_raw_answer; min_sha256_id_id_seed",
    "donor_reuse": True,
    "risk": "Lexical heuristic only; disjoint signatures do not prove different species or true negatives.",
    "labels_and_scorer_modified": False,
}
BUDGET = {"total_optimizer_updates": 128, "total_training_sample_forwards": 2048,
          "total_positive_label_exposures": 1024, "total_counterfactual_conditioned_forwards": 1024,
          "unique_train_count_per_arm": 512, "positive_exposures_per_arm": 512,
          "counterfactual_forwards_per_arm": 512,
          "comparison": "same forwards/exposures/updates, not backward FLOPs",
          "warning": "Counterfactual conditioned forwards are not new training data."}
SOURCE_TRAIN_ID_SHA256 = "1cd7f97322f49a9dabdf439f1b4f9cde93dc319ce89ebdb3db8d9eb27f9474d7"
COMMON_SEALED_FILES = ("parent_reference.json", "prepare.json", "protected_assets_before.json")


def close(a, b, label):
    require(math.isfinite(a) and math.isfinite(b) and
            math.isclose(a, b, rel_tol=2e-6, abs_tol=2e-6), label + " differs")


def normalized_answer(answer):
    require(isinstance(answer, str), "answer must be a string")
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", answer).casefold()))


def entity_signature(answer):
    tokens = normalized_answer(answer).split()
    if len(tokens) > ENTITY_CONTRACT["max_tokens"]:
        return frozenset()
    return frozenset(tokens) - set(ENTITY_CONTRACT["filter_tokens"])


def validate_donor_plan(prepared, summary):
    """Recompute lexical donor selection using signed CPU records, never cache tensors."""
    ids, tasks = prepared["train_ids"], prepared["train_task_ids"]
    require(len(ids) == len(set(ids)) == len(tasks) == 512 and
            all(type(t) is int and 0 <= t < 6 for t in tasks), "invalid Train tasks/IDs")
    plan = prepared["donor_plan"]
    rows = plan["rows"]
    require(len(rows) == 512 and plan["entity_contract"] == ENTITY_CONTRACT and
            plan["train_id_sha256"] == id_hash(ids), "donor plan contract differs")
    raw = summary["fixed512_task1_raw_records"]
    require(len(raw) == tasks.count(1) and
            [r["sample_id"] for r in raw] == [sid for sid, t in zip(ids, tasks) if t == 1] and
            all(type(r["stage2_task_id"]) is int and r["stage2_task_id"] == 1 and
                r["dataset"] == r["sample_id"].split("::", 1)[0] for r in raw),
            "supervision task1 Train binding differs")
    if "counts" in prepared:
        require(prepared["counts"] == {str(t): tasks.count(t) for t in range(6)},
                "prepare task counts differ")
    answers = {r["sample_id"]: normalized_answer(r["answer"]) for r in raw}
    signatures = [entity_signature(answers[sid]) if task == 1 else frozenset()
                  for sid, task in zip(ids, tasks)]
    for i, row in enumerate(rows):
        require(row["sample_id"] == ids[i] and type(row["eligible"]) is bool and
                row["eligible"] == bool(signatures[i]) and
                row["signature"] == sorted(signatures[i]), "eligibility/signature/order differs")
        require(isinstance(row["visual_sha256"], str) and
                re.fullmatch(r"[a-f0-9]{64}", row["visual_sha256"]) is not None,
                "invalid visual hash")
    for i, row in enumerate(rows):
        choices = []
        if signatures[i]:
            require(bool(row["pair_id"]), "eligible pair identity missing")
            for j, donor in enumerate(rows):
                if (signatures[j] and ids[i].split("::", 1)[0] == ids[j].split("::", 1)[0]
                        and donor["pair_id"] and row["pair_id"] != donor["pair_id"]
                        and row["visual_sha256"] != donor["visual_sha256"]
                        and answers[ids[i]] != answers[ids[j]]
                        and signatures[i].isdisjoint(signatures[j])):
                    digest = hashlib.sha256(f"{ids[i]}\0{ids[j]}\0{TRAINING['seed']}".encode()).hexdigest()
                    choices.append((digest, ids[j], j))
            require(bool(choices), "no eligible donor; resampling prohibited")
        j = min(choices)[2] if choices else i
        donor = rows[j]
        different_answer = answers.get(ids[i]) != answers.get(ids[j]) if i != j else False
        require(type(row["donor_index"]) is int and row["donor_index"] == j and
                row["donor_id"] == ids[j] and row["donor_signature"] == sorted(signatures[j]) and
                row["donor_visual_sha256"] == donor["visual_sha256"] and
                row["donor_pair_id"] == donor["pair_id"] and
                type(row["different_answer"]) is bool and row["different_answer"] == different_answer and
                type(row["different_visual"]) is bool and
                row["different_visual"] == (row["visual_sha256"] != donor["visual_sha256"]),
                "donor minimum hash/index/metadata differs")
    counts = Counter(row["donor_id"] for row in rows if row["eligible"])
    reuse = sum(n - 1 for n in counts.values())
    require(type(plan["eligible_count"]) is int and plan["eligible_count"] == sum(bool(s) for s in signatures) and
            plan["donor_use_counts"] == dict(sorted(counts.items())) and
            type(plan["donor_reuse_count"]) is int and plan["donor_reuse_count"] == reuse,
            "donor counts differ")
    require(bool(counts), "no eligible Train entity rows")
    return {"rows_independently_checked": 512, "eligible_count": plan["eligible_count"],
            "donor_reuse_count": reuse, "visual_hashes": "signed_runtime_records_not_cache_replayed"}


def validate_margin_trace(steps, prepared, arm):
    require(arm in ARMS and len(steps) == 64, "invalid arm/update budget")
    tasks, ids = prepared["train_task_ids"], prepared["train_ids"]
    rows = prepared["donor_plan"]["rows"]
    for i, step in enumerate(steps):
        lo = i * 8
        require(step["task_ids"] == tasks[lo:lo+8] and
                step["counterfactual_forwards"] == (i + 1) * 8, "update tasks/forward budget differ")
        micros = step["micro_trace"]
        require(len(micros) == 4, "four micro batches required")
        totals, regularizers = [], []
        for j, micro in enumerate(micros):
            start = lo + j * 2
            mask = [r["eligible"] for r in rows[start:start+2]]
            require(micro["micro"] == j and micro["sample_ids"] == ids[start:start+2] and
                    micro["task_ids"] == tasks[start:start+2] and
                    all(type(v) is bool for v in micro["eligible_mask"]) and
                    micro["eligible_mask"] == mask and
                    micro["donor_ids"] == [r["donor_id"] for r in rows[start:start+2]],
                    "micro stream/mask/donors differ")
            positive, negative = micro["raw_per_sample_language_loss"], micro["wrong_per_sample_language_loss"]
            vector = micro["margin_vector"]
            require(len(positive) == len(negative) == len(vector) == 2 and
                    all(type(v) in (int, float) and math.isfinite(v) for v in positive + negative + vector),
                    "micro loss invalid")
            expected = [float(m) * max(0., MARGIN_CONTRACT["margin"] + p - n)
                        for p, n, m in zip(positive, negative, mask)]
            for a, b in zip(vector, expected):
                close(a, b, "per sample margin")
            margin = sum(expected) / 2
            language = sum(positive) / 2
            close(margin, micro["margin_mean"], "margin mean over all samples")
            close(language, micro["weighted_language_loss"], "correct language mean")
            close(micro["wrong_regularizer_weight"], 0., "wrong regularizer excluded")
            regularizer = micro["moe_loss"]
            total = language + regularizer + (MARGIN_CONTRACT["coefficient"] * margin
                                             if arm == "visual_margin" else 0.)
            close(total, micro["weighted_total"], "micro total objective")
            regularizers.append(regularizer)
            totals.append(total)
        close(sum(totals) / 4, step["mean_loss"], "total objective")
        close(sum(regularizers) / 4, step["moe_loss"], "correct regularizer unchanged")
    return {"micro_formulas_recomputed": 256, "counterfactual_forwards": 512,
            "margin_coefficient": .1 if arm == "visual_margin" else 0.}


def verify_source(config, prepared, inputs):
    source_config_path = checked(config["source_registration"])
    source_result_path = checked(config["source_result"])
    source_audit = read_json(checked(config["source_audit"]))
    source_result, source_config = read_json(source_result_path), read_json(source_config_path)
    require(source_config["schema"] == "agrimoe.task_retention.v1" and
            source_result["schema"] == "agrimoe.task_retention.result.v1" and
            source_result["status"] == "COMPLETE" and source_result["continue_gate_passed"] is False and
            source_audit["status"] == "AUDIT_PASS" and
            source_audit["schema"] == "agrimoe.task_retention.completion_audit.v1" and
            source_audit["result_sha256"] == config["source_result"]["sha256"] and
            source_audit["registration_sha256"] == config["source_registration"]["sha256"] and
            source_audit["promote"] is False and source_result["promote"] is False and
            source_audit["continue_gate_passed"] is False and
            source_result["gate_results"] == dict.fromkeys(
                ("joint_vs_plant_weight2", "frozen_parent_vs_plant_weight2"), False) and
            source_result["next_step"] == "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION", "prior rejected recipe differs")
    require(config["paper_evidence_manifests"][:3] == source_config["paper_evidence_manifests"],
            "old paper manifests changed")
    nested = read_json(checked(source_config["source_registration"]))
    require(nested["schema"] == "agrimoe.moe_lr_retention.v1", "nested original registration differs")
    for name in ("parent_registration", "rollback_result", "rollback_audit"):
        require(config[name] == nested[name], "original parent/rollback binding differs")
    report = read_json(checked(config["supervision_report"]))
    summary = read_json(checked(config["train_summary"]))
    require(report["status"] == "AUDIT_PASS" and
            report["schema"] == "agrimoe.plant_supervision.v1.report" and
            summary["schema"] == "agrimoe.plant_supervision.v1.train_summary" and
            report["outputs"]["train_summary.json"]["sha256"] == config["train_summary"]["sha256"] and
            checked(report["outputs"]["train_summary.json"]).resolve() ==
            checked(config["train_summary"]).resolve() and
            all(report[name] == config[name] for name in
                ("source_registration", "source_result", "source_audit")),
            "supervision evidence binding differs")
    for spec in report.get("lineage", []):
        checked(spec)
    require_registered_inputs(inputs, report.get("inputs", {}))
    old_prepare_path = resolve(source_config["output_dir"]) / "prepare.json"
    require(inputs.get(str(old_prepare_path.resolve())) == source_audit["prepare_sha256"],
            "source prepare not anchored")
    old_prepare = read_json(checked({"path": str(old_prepare_path), "sha256": source_audit["prepare_sha256"]}))
    require(prepared["train_ids"] == old_prepare["train_ids"] and
            prepared["calibration_ids"] == old_prepare["calibration_ids"] and
            prepared["train_task_ids"] == old_prepare["train_task_ids"] and
            prepared["train_id_sha256"] == SOURCE_TRAIN_ID_SHA256, "single factor data drift")


def audit(config_path: Path) -> dict:
    config = read_json(config_path)
    out = resolve(config["output_dir"])
    result, seal = preflight(out, config)
    require(config.get("schema") == "agrimoe.visual_margin.v1" and
            config.get("scope") == SCOPE and config.get("gate") == GATE and
            config.get("training") == TRAINING and
            config.get("group_learning_rates") == GROUP_LEARNING_RATES and
            config.get("margin_contract") == MARGIN_CONTRACT and
            config.get("entity_contract") == ENTITY_CONTRACT and config.get("budget") == BUDGET, "fixed registration contract differs")
    require(result["scope"] == SCOPE and result["training"] == TRAINING and
            result["promote"] is False, "result scope/training/promotion differs")
    for key, value in (("total_optimizer_updates", 128), ("total_train_exposures", 1024),
                       ("total_training_sample_forwards", 2048),
                       ("total_positive_label_exposures", 1024),
                       ("total_counterfactual_conditioned_forwards", 1024),
                       ("unique_train_count_per_arm", 512), ("calibration_count_per_arm", 256),
                       ("initial_weights_equal", True)):
        require(result[key] == value, f"result {key} differs")
    for name in ("scripts/tune_agrimoe_visual_margin_v1.py",
                 "tests/test_tune_agrimoe_visual_margin_v1.py",
                 "scripts/audit_agrimoe_visual_margin_v1.py",
                 "tests/test_audit_agrimoe_visual_margin_v1.py"):
        require(name in config["code"] and checked(config["code"][name]).resolve() == ROOT / name,
                "pilot code registration differs")
    code_hashes = {}
    parent_registration = read_json(checked(config["parent_registration"]))
    rollback_result_path = checked(config["rollback_result"])
    rollback_result = read_json(rollback_result_path)
    rollback_audit = read_json(checked(config["rollback_audit"]))
    require(rollback_result.get("status") == "COMPLETE" and
            rollback_result.get("promote") is False and
            rollback_result.get("total_optimizer_updates") == 0 and
            rollback_result.get("joint_predictions_reproduced") is True and
            rollback_audit.get("status") == "AUDIT_PASS" and
            rollback_audit.get("promote") is False and
            rollback_audit.get("optimizer_updates") == 0 and
            rollback_audit.get("result_sha256") == config["rollback_result"]["sha256"],
            "completed reproduced rollback and matching audit required")
    rollback_registration = read_json(rollback_result_path.parent / "registration.json")
    require(rollback_registration["artifacts"]["connector_registration"] == config["parent_registration"],
            "rollback parent registration differs")
    for spec in rollback_registration["artifacts"].values():
        checked(spec)
    visual = read_json(checked(parent_registration["visual_path_registration"]))
    prior = read_json(checked(visual["contract_registration"]))
    paths = {name: checked(spec) for name, spec in prior["artifacts"].items()}
    old = read_json(paths["source_registration"])
    for registration in (config, parent_registration, rollback_registration, visual, prior, old):
        for spec in registration.get("code", registration.get("code_sha256", {})).values():
            path = checked(spec)
            code_hashes[str(path)] = spec["sha256"]
    for name in ("visual_path_result", "visual_path_audit"):
        checked(parent_registration[name])
    require(read_json(checked(parent_registration["visual_path_audit"]))["status"] == "AUDIT_PASS",
            "visual-path audit not passed")
    baseline_seal = read_json(paths["baseline_seal"])
    for name, artifact in (("fixed/predictions.json", "baseline_predictions"),
                           ("fixed/checkpoint_final.pt", "checkpoint")):
        require(baseline_seal.get("sealed_before_scoring") is True and
                baseline_seal["artifacts"][name] == prior["artifacts"][artifact]["sha256"],
                "initial baseline seal differs")
    prepared = read_json(out / "prepare.json")
    inputs = verify_input_hashes(prepared, out)
    verify_source(config, prepared, inputs)
    require(all(prepared[name] == config[name] for name in
                ("margin_contract", "entity_contract", "budget")), "prepare contracts differ")
    donor_audit = validate_donor_plan(prepared, read_json(checked(config["train_summary"])))
    verify_runtime_manifest(prepared, inputs)
    require_registered_inputs(inputs, config, parent_registration, rollback_registration, visual, prior, old)
    require(inputs.get(str((rollback_result_path.parent / "registration.json").resolve())) ==
            sha256_file(rollback_result_path.parent / "registration.json"),
            "rollback registration input differs")
    paper_evidence = verify_paper_evidence(config)
    ids = prepared["train_ids"]
    require(prepared["unique_train_count"] == 512 and prepared["calibration_count"] == 256 and
            id_hash(ids) == prepared["train_id_sha256"] and
            prepared["calibration_id_sha256"] == prior["cohort_id_sha256"], "prepare IDs/budget differ")
    require(sorted(Counter(sid.split("::", 1)[0] for sid in ids).values()) == [256, 256],
            "Train dataset counts differ")
    roles = read_json(paths["optimizer_audit"])["trainable_names"]
    require(prepared["groups"] == {r: sorted(ns) for r, ns in roles.items()},
            "prepare registered groups differ")
    require(prepared["calibration_ids"] and len(set(prepared["calibration_ids"])) == 256 and
            id_hash(prepared["calibration_ids"]) == prior["cohort_id_sha256"],
            "prepare Development order differs")
    initial = load_small_checkpoint(paths["checkpoint"])["trainable_model"]
    arm_audits, starts = {}, {}
    for arm in ARMS:
        folder = out / arm
        start = read_json(folder / "optimizer_start_audit.json")
        starts[arm] = start
        arm_audits[arm] = {
            "checkpoint": validate_checkpoint(initial, load_small_checkpoint(folder / "checkpoint_final.pt"),
                start, read_json(folder / "frozen_parameter_audit.json"), roles, arm),
            "trace": validate_trace(read_json(folder / "updates.json"), ids, start["active_names"], arm),
        }
        trace = read_json(folder / "updates.json")
        arm_audits[arm]["margin"] = validate_margin_trace(trace, prepared, arm)
        init = load_small_checkpoint(folder / "initial_small_checkpoint.pt")
        require(init.get("updates") == 0 and init.get("arm") == arm, "initial checkpoint metadata differs")
        require(set(init["trainable_model"]) == set(initial) and
                all(torch.equal(v, init["trainable_model"][n]) for n, v in initial.items()),
                "initial small restore differs")
    require(starts["joint"]["frozen_names"] == starts["visual_margin"]["frozen_names"] and
            starts["joint"]["frozen_fingerprint"] == starts["visual_margin"]["frozen_fingerprint"],
            "full frozen runtime pair differs")
    require(starts["joint"]["initial_fingerprint"] == starts["visual_margin"]["initial_fingerprint"],
            "arm initial fingerprints differ")
    require(starts["joint"]["training_capacity_factor"] == starts["visual_margin"]["training_capacity_factor"],
            "arm training capacities differ")
    # Only small JSON references are read; never load the source cache or parent 3B model.
    scored = {}
    for arm in ARMS:
        scored_path = out / arm / "scored.json"
        require(scored_path.stat().st_mtime_ns >= (out / "prediction_seal.json").stat().st_mtime_ns,
                "scoring predates joint seal")
        scored[arm] = validate_rows(read_json(out / arm / "predictions.json"),
                                    read_json(scored_path), prior["cohort_id_sha256"])
    evidence = read_json(paths["prior_evidence_manifest"])["artifacts"]
    require(len(evidence) == 20 and len({e["path"] for e in evidence}) == 20, "old20 evidence required")
    for spec in evidence:
        checked(spec)
    parent_scored_path = paths["baseline_predictions"].with_name("predictions_scored.json")
    require(any(resolve(spec["path"]).resolve() == parent_scored_path.resolve() for spec in evidence),
            "parent scored references missing from pinned old evidence")
    require(read_json(out / "parent_reference.json") == read_json(paths["baseline_predictions"]),
            "sealed parent raw differs from pinned baseline")
    require((out / "parent_scored.json").stat().st_mtime_ns >=
            (out / "prediction_seal.json").stat().st_mtime_ns, "parent scoring predates joint seal")
    parent = validate_rows(read_json(out / "parent_reference.json"),
                           read_json(out / "parent_scored.json"), prior["cohort_id_sha256"])
    pinned_parent = validate_rows(read_json(paths["baseline_predictions"]),
                                  read_json(parent_scored_path), prior["cohort_id_sha256"])
    assert_same(parent, pinned_parent, "parent scored")
    comparison = compare(scored["joint"], scored["visual_margin"])
    # Comparing to pinned parent scores also independently anchors both arms' references.
    joint_vs_parent = compare(parent, scored["joint"])
    assert_same(result["comparisons"]["joint_vs_parent"], joint_vs_parent, "joint_vs_parent")
    parent_comparison = compare(parent, scored["visual_margin"])
    assert_same(result["comparisons"]["joint_vs_visual_margin"], comparison, "comparison")
    assert_same(result["comparisons"]["frozen_parent_vs_visual_margin"], parent_comparison, "parent_comparison")
    gate_results = {"joint_vs_visual_margin": gate(comparison),
                    "frozen_parent_vs_visual_margin": gate(parent_comparison)}
    require(result["gate"] == GATE and result["gate_results"] == gate_results,
            "gate attestation differs")
    passed = all(gate_results.values())
    require(result["continue_gate_passed"] is passed, "two-comparison gate decision differs")
    require(result["next_step"] == ("REGISTER_SCALE_AND_THREE_SEEDS" if passed else
                                   "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION"), "next step differs")
    manifest = read_json(checked(old["inputs"]["protected_assets_manifest"]))
    assets = []
    for spec in manifest["assets"]:
        path = checked(spec)
        assets.append({"path": spec["path"], "sha256": spec["sha256"], "size": path.stat().st_size})
    require(len(assets) == 9 and len({a["path"] for a in assets}) == 9, "nine protected assets required")
    require(prepared["protected_assets"] == assets, "prepare protected assets differ")
    require_registered_inputs(inputs, {"assets": assets}, {"artifacts": evidence},
                              {"artifacts": paper_evidence})
    for name in ("protected_assets_before.json", "protected_assets_verified.json"):
        require(read_json(out / name) == assets, "protected assets changed")
    report = {"status": "AUDIT_PASS", "schema": "agrimoe.visual_margin.completion_audit.v1",
              "scope": SCOPE, "promote": False, "continue_gate_passed": passed,
              "config_sha256": sha256_file(config_path), "registration_sha256": seal["registration_sha256"],
              "joint_seal_sha256": sha256_file(out / "prediction_seal.json"),
              "result_sha256": sha256_file(out / "result.json"),
              "prepare_sha256": sha256_file(out / "prepare.json"),
              "initial_checkpoint": prior["artifacts"]["checkpoint"],
              "sealed_artifacts": seal["artifacts"], "code_artifacts": code_hashes,
              "arms": arm_audits, "comparison": comparison, "parent_comparison": parent_comparison,
              "joint_vs_parent": joint_vs_parent,
              "protected_assets": assets, "prior_evidence_artifacts": evidence,
              "paper_evidence_artifacts": paper_evidence, "inputs_sha256": inputs,
              "verification_model_forwards": 0, "checkpoint_load_device": "cpu",
              "group_learning_rates": GROUP_LEARNING_RATES, "gate_results": gate_results,
              "donor_audit": donor_audit,
              "parent_scored_sha256": sha256_file(out / "parent_scored.json"),
              "cpu_helper_sha256": sha256_file(Path(_helpers.__file__)),
              "scored_sha256": {a: sha256_file(out / a / "scored.json") for a in ARMS},
              "scope_limits": ["Previously consumed Development; not independent confirmation or Test.",
                               "Finite gradients/per-step updates are sealed runtime attestations; no replay.",
                               "Full base initial equality and frozen invariance are runtime fingerprint records only; small checkpoints independently verified on CPU.",
                               "Visual hashes/pair identities and no-grad versus gradient forward execution are sealed runtime/code records, not replayed cache/model verification."]}
    require(result["schema"] == "agrimoe.visual_margin.result.v1" and
            result["arms"] == list(ARMS) and result["protected_assets_unchanged"] is True and
            all(result[name] == config[name] for name in
                ("source_registration", "source_result", "source_audit")),
            "result registration/topology differs")
    require(result["group_learning_rates"] == result["actual_group_learning_rates"] == GROUP_LEARNING_RATES,
            "result group learning rates differ")
    require(result["artifacts"] == seal["artifacts"] and
            result["prediction_seal_sha256"] == sha256_file(out / "prediction_seal.json") and
            result["initial_fingerprint"] == starts["joint"]["initial_fingerprint"] and
            result["initial_small_fingerprint"] == starts["joint"]["initial_small_fingerprint"] and
            result["train_id_sha256"] == prepared["train_id_sha256"] and
            result["calibration_id_sha256"] == seal["cohort_id_sha256"] == prepared["calibration_id_sha256"],
            "result/seal/prepare attestations differ")
    # Recheck the sealed inputs before publishing and never overwrite an existing audit.
    for name, digest in seal["artifacts"].items():
        checked({"path": str(out / name), "sha256": digest})
    require(read_json(config_path) == read_json(out / "registration.json") == config,
            "registration changed during audit")
    verify_input_hashes(prepared, out)
    verify_paper_evidence(config)
    verify_runtime_manifest(prepared, inputs)
    verify_source(config, prepared, inputs)
    for spec in manifest["assets"]:
        checked(spec)
    require(all(result[name] == config[name] for name in
                ("margin_contract", "entity_contract", "budget", "supervision_report",
                 "train_summary", "paper_evidence_manifests")), "result contracts differ")
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with (out / "completion_audit.json").open("x") as stream:
        stream.write(serialized)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
