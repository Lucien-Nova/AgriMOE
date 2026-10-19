#!/usr/bin/env python3
"""Build, execute, and finalize frozen single-run external VLM Test jobs.

The GPU worker consumes a reference-free job.  References are reconstructed
only by the CPU finalizer from the immutable retained manifests.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
STATE = "EXTERNAL_SINGLE_RUN_TEST_AUTHORIZED"
JOB_STATE = "REFERENCE_FREE_RETAINED_TEST_JOB"
SEED = 20260891
MODEL_IDS = (
    "rsgpt_reproduction_track_b",
    "geochat_7b",
    "skysensegpt_7b",
    "agrichat_7b",
    "skyeyegpt",
)


def digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def checked(entry: dict[str, Any]) -> Path:
    path = resolve(entry["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    if digest(path) != entry["sha256"]:
        raise ValueError(f"registered artifact changed: {path}")
    return path


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_lock(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    path = path.resolve()
    actual = digest(path)
    if actual != expected_sha256:
        raise ValueError("single-run Test lock SHA-256 mismatch")
    lock = json.loads(path.read_text())
    if lock.get("state") != STATE:
        raise PermissionError("single-run formal Test is not authorized")
    if lock.get("test_allowed") is not True or lock.get("holdout_allowed") is not False:
        raise PermissionError("invalid Test/Holdout boundary")
    if int(lock.get("seed", -1)) != SEED:
        raise ValueError("single-run adaptation seed changed")
    if tuple(lock.get("model_ids", ())) != MODEL_IDS:
        raise ValueError("single-run model registry changed")
    if set(lock.get("jobs", {})) != set(MODEL_IDS):
        raise ValueError("single-run Test jobs do not cover the frozen model registry")
    if int(lock.get("sample_count", -1)) != sum(
        int(entry["records"]) for entry in lock.get("manifests", ())
    ):
        raise ValueError("single-run Test sample count is inconsistent")
    for group in ("implementation", "contracts"):
        for entry in lock.get(group, ()):
            checked(entry)
    checked(lock["test_job"])
    for model_id, job in lock["jobs"].items():
        if job.get("model_id") != model_id or int(job.get("seed", -1)) != SEED:
            raise ValueError(f"invalid frozen identity for {model_id}")
        checked(job["model_config"])
        checked(job["checkpoint_artifact"])
        for evidence in job.get("evidence", ()):
            checked(evidence)
        if not resolve(job["checkpoint_path"]).is_dir():
            raise FileNotFoundError(resolve(job["checkpoint_path"]))
    return lock, actual


def validate_reference_free_records(records: list[dict[str, Any]], expected_count: int) -> None:
    if len(records) != expected_count:
        raise ValueError("reference-free Test job count changed")
    identities = set()
    for position, row in enumerate(records):
        if "reference" in row or "answer" in row:
            raise ValueError(f"reference leaked into Test job row {position}")
        identity = tuple(str(row.get(key, "")) for key in ("dataset", "split", "question_id"))
        if not all(identity):
            raise ValueError(f"blank Test identity at row {position}")
        if identity in identities:
            raise ValueError(f"duplicate Test identity at row {position}")
        identities.add(identity)
        paths = row.get("image_paths")
        if not isinstance(paths, list) or not paths:
            raise ValueError(f"missing Test image at row {position}")
        prompt = row.get("prompt", {})
        if not all(key in prompt for key in ("system", "user", "max_new_tokens")):
            raise ValueError(f"incomplete frozen prompt at row {position}")


def load_test_job(lock: dict[str, Any]) -> dict[str, Any]:
    job = json.loads(checked(lock["test_job"]).read_text())
    if job.get("state") != JOB_STATE or job.get("reference_free") is not True:
        raise PermissionError("Test job is not registered as reference-free")
    validate_reference_free_records(job.get("records", []), int(lock["sample_count"]))
    return job


def build_reference_free_job(source_path: Path, source_sha256: str, output: Path) -> None:
    if digest(source_path) != source_sha256:
        raise ValueError("source Test registration SHA-256 mismatch")
    source = json.loads(source_path.read_text())
    if source.get("test_allowed") is not True or source.get("holdout_allowed") is not False:
        raise PermissionError("source registration does not authorize retained Test")

    from agrimoe.data.formal import RetainedEvaluationDataset
    from agrimoe.evaluation.formal_runner import from_retained_sample, image_layout_text
    from agrimoe.evaluation.formal_vlm import build_formal_prompt

    records: list[dict[str, Any]] = []
    for entry in source["manifests"]:
        manifest = checked(entry)
        dataset = RetainedEvaluationDataset(
            manifest,
            expected_manifest_sha256=entry["sha256"],
            verify_image_hashes=True,
        )
        if len(dataset) != int(entry["records"]):
            raise ValueError(f"retained manifest count changed: {entry['name']}")
        for retained in dataset:
            sample = from_retained_sample(retained)
            prompt = build_formal_prompt(
                sample.question,
                answer_mode=sample.answer_mode,
                options=sample.options,
                valid_letters=sample.valid_letters,
                image_layout=image_layout_text(sample),
            )
            records.append(
                {
                    "sample_id": sample.sample_id,
                    "question_id": sample.question_id,
                    "dataset": sample.dataset,
                    "split": sample.split,
                    "task_category": sample.task_category,
                    "question": sample.question,
                    "image_paths": [str(path) for path in sample.image_paths],
                    "image_labels": list(sample.image_labels),
                    "answer_mode": sample.answer_mode,
                    "options": list(sample.options),
                    "valid_letters": list(sample.valid_letters),
                    "prompt": {
                        "system": prompt.system,
                        "user": prompt.user,
                        "max_new_tokens": prompt.max_new_tokens,
                    },
                }
            )
        print(f"Verified and materialized {entry['name']}: {len(dataset)}", flush=True)
    validate_reference_free_records(records, int(source["sample_count"]))
    atomic_json(
        output,
        {
            "schema_version": 1,
            "state": JOB_STATE,
            "scope": "Reference-free common retained Test prompts for single-run external VLMs",
            "reference_free": True,
            "source_registration": str(source_path.resolve()),
            "source_registration_sha256": source_sha256,
            "record_count": len(records),
            "records": records,
        },
    )
    print(json.dumps({"status": "PASS", "records": len(records), "sha256": digest(output)}))


def grid_image(record: dict[str, Any], directory: Path) -> tuple[list[Path], str | None]:
    paths = [Path(path) for path in record["image_paths"]]
    if len(paths) <= 1:
        return paths, None
    labels = record.get("image_labels", [])
    if len(labels) != len(paths):
        raise ValueError(f"multi-image labels missing: {record['question_id']}")

    from PIL import Image, ImageDraw, ImageOps

    columns = math.ceil(math.sqrt(len(paths)))
    rows = math.ceil(len(paths) / columns)
    canvas = Image.new("RGB", (columns * 336, rows * 368), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (path, label) in enumerate(zip(paths, labels)):
        left, top = (index % columns) * 336, (index // columns) * 368
        with Image.open(path) as image:
            tile = ImageOps.contain(image.convert("RGB"), (336, 336))
        canvas.paste(tile, (left + (336 - tile.width) // 2, top + 32))
        draw.text((left + 8, top + 8), str(label), fill="black")
    directory.mkdir(parents=True, exist_ok=True)
    identity = json.dumps(
        [record["dataset"], record["split"], record["question_id"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    path = directory / (hashlib.sha256(identity.encode()).hexdigest() + ".png")
    if not path.is_file():
        canvas.save(path)
    return [path], digest(path)


def _prompt_dict(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": record["prompt"]["system"],
        "user": record["prompt"]["user"],
        "max_new_tokens": int(record["prompt"]["max_new_tokens"]),
    }


def load_predictor(job: dict[str, Any]) -> tuple[Callable[[dict[str, Any], list[Path]], str], bool]:
    model_id = job["model_id"]
    config_path = resolve(job["model_config"]["path"])
    config = json.loads(config_path.read_text())
    checkpoint = resolve(job["checkpoint_path"])

    if model_id in {"geochat_7b", "skysensegpt_7b"}:
        from agrimoe.evaluation.formal_runner import FormalInferenceSample
        from agrimoe.evaluation.formal_vlm import FormalPrompt
        from agrimoe.models.formal_vlm.geochat import GeoChatFormalAdapter
        from scripts import run_external_vlm_unified as unified

        unified.verify_prompt_contract(config)
        unified.verify_implementation(config)
        unified.load_contract(config)
        unified.verify_family_identity(config)
        model = config["model"]
        adapter = GeoChatFormalAdapter(
            unified.resolve(model["path"]),
            source_root=unified.resolve(model["source_root"]),
            vision_tower_path=unified.resolve(model["vision_tower_path"]),
            model_id=model_id,
            adapter_path=checkpoint,
        )

        def predict(record: dict[str, Any], paths: list[Path]) -> str:
            sample = FormalInferenceSample(
                sample_id=record["sample_id"],
                question_id=record["question_id"],
                dataset=record["dataset"],
                split=record["split"],
                task_category=record["task_category"],
                question=record["question"],
                image_paths=tuple(paths),
                answer_mode=record["answer_mode"],
                options=tuple(record.get("options", ())),
                valid_letters=tuple(record.get("valid_letters", ())),
                image_labels=tuple(record.get("image_labels", ())),
            )
            prompt = FormalPrompt(
                **_prompt_dict(record),
                answer_mode=record["answer_mode"],
                options=tuple(record.get("options", ())),
                valid_letters=tuple(record.get("valid_letters", ())),
            )
            return adapter.generate(sample, prompt)

        return predict, False

    if model_id in {"agrichat_7b", "skyeyegpt"}:
        import torch
        from PIL import Image

        from scripts import run_native_vlm_adaptation as native

        config = native.load_config(config_path, job["model_config"]["sha256"])
        if model_id == "agrichat_7b":
            model, processor, _, _ = native.load_agrichat(config, checkpoint)
            model = model.to("cuda").eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            model.config.use_cache = True

            def predict(record: dict[str, Any], paths: list[Path]) -> str:
                images = []
                for path in paths:
                    with Image.open(path) as source:
                        images.append(source.convert("RGB").copy())
                content = [{"type": "image"} for _ in paths]
                content.append({"type": "text", "text": record["prompt"]["user"]})
                messages = [
                    {"role": "system", "content": record["prompt"]["system"]},
                    {"role": "user", "content": content},
                ]
                rendered = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(text=[rendered], images=images, return_tensors="pt")
                inputs = {name: value.to("cuda") for name, value in inputs.items()}
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        num_beams=1,
                        repetition_penalty=1.0,
                        max_new_tokens=int(record["prompt"]["max_new_tokens"]),
                        use_cache=True,
                    )
                continuation = generated[:, inputs["input_ids"].shape[1] :]
                return processor.batch_decode(continuation, skip_special_tokens=True)[0].strip()

            return predict, True

        model, processor, _, _ = native.load_skyeye(config, None)
        native.load_skyeye_adapter(model, checkpoint)
        model = model.to("cuda").eval()
        if hasattr(model.llama_model, "gradient_checkpointing_disable"):
            model.llama_model.gradient_checkpointing_disable()
        if hasattr(model.llama_model, "config"):
            model.llama_model.config.use_cache = True
        from minigpt4.conversation.conversation import Chat, CONV_VISION_minigptv2

        chat = Chat(model, processor, device="cuda:0")

        def predict(record: dict[str, Any], paths: list[Path]) -> str:
            if len(paths) != 1:
                raise ValueError("SkyEyeGPT requires one image or one registered grid")
            with Image.open(paths[0]) as source:
                image = source.convert("RGB").copy()
            conversation = CONV_VISION_minigptv2.copy()
            conversation.system = record["prompt"]["system"]
            embeddings: list[Any] = []
            chat.upload_img(image, conversation, embeddings)
            chat.encode_img(embeddings)
            chat.ask(record["prompt"]["user"], conversation)
            generation = chat.answer_prepare(
                conversation,
                embeddings,
                max_new_tokens=int(record["prompt"]["max_new_tokens"]),
                num_beams=1,
                min_length=1,
                repetition_penalty=1.0,
                length_penalty=1.0,
                temperature=1.0,
                max_length=2000,
            )
            generation["do_sample"] = False
            generation.pop("temperature", None)
            generation.pop("top_p", None)
            output = chat.model_generate(**generation)[0]
            decoded = chat.model.llama_tokenizer.decode(output, skip_special_tokens=True)
            return decoded.split("###")[0].split("Assistant:")[-1].strip()

        return predict, False

    if model_id == "rsgpt_reproduction_track_b":
        import torch
        from PIL import Image

        from scripts import run_rsgpt_track_b_adaptation as rsgpt

        model, processor = rsgpt.load_model(config, adapter_path=checkpoint)
        rsgpt.configure_compute_dtype(model, config)
        model.requires_grad_(False)
        model.eval()
        model.llm_model.gradient_checkpointing_disable()
        model.llm_model.config.use_cache = True

        def predict(record: dict[str, Any], paths: list[Path]) -> str:
            if len(paths) != 1:
                raise ValueError("RSGPT requires one image or one registered grid")
            with Image.open(paths[0]) as source:
                image = processor(source.convert("RGB")).unsqueeze(0).to("cuda")
            text = record["prompt"]["system"] + "\n\n" + record["prompt"]["user"]
            with torch.inference_mode():
                generated = model.generate(
                    {"image": image, "prompt": text},
                    use_nucleus_sampling=False,
                    num_beams=1,
                    max_length=int(record["prompt"]["max_new_tokens"]),
                    min_length=1,
                    num_captions=1,
                )
            return generated[0].strip() if generated else ""

        return predict, False

    raise ValueError(f"unsupported single-run model: {model_id}")


def read_resume(
    path: Path,
    records: list[dict[str, Any]],
    *,
    model_id: str,
    checkpoint_sha256: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) > len(records):
        raise ValueError("single-run resume contains too many predictions")
    for index, row in enumerate(rows):
        expected = records[index]
        identity = tuple(str(row.get(key, "")) for key in ("dataset", "split", "question_id"))
        registered = tuple(str(expected[key]) for key in ("dataset", "split", "question_id"))
        if identity != registered:
            raise ValueError(f"single-run resume identity drift at row {index}")
        if row.get("model_id") != model_id:
            raise ValueError(f"single-run resume model drift at row {index}")
        if row.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError(f"single-run resume checkpoint drift at row {index}")
        if "reference" in row or "answer" in row:
            raise ValueError(f"reference leaked into prediction row {index}")
    return rows


def run_job(
    lock: dict[str, Any],
    lock_sha256: str,
    model_id: str,
    *,
    stop_after: int | None = None,
    execution_gpu_uuid: str | None = None,
) -> None:
    job = lock["jobs"][model_id]
    expected_gpu = job["gpu_uuid"]
    physical_gpu = execution_gpu_uuid or expected_gpu
    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise PermissionError(f"{model_id} is not on the requested physical GPU UUID")
    test_job = load_test_job(lock)
    records = test_job["records"]
    output = resolve(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {
            "lock_sha256": lock_sha256,
            "model_id": model_id,
            "seed": SEED,
            "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
            "gpu_uuid": expected_gpu,
        }
        identity_path = output / "execution_identity.json"
        if identity_path.is_file():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("single-run execution identity changed")
        elif (output / "predictions.jsonl").exists():
            raise ValueError("predictions exist without an execution identity")
        else:
            atomic_json(identity_path, identity)
        complete = output / "predictions_complete.json"
        if complete.is_file():
            report = json.loads(complete.read_text())
            if report.get("identity") != identity or report.get("predictions_sha256") != digest(
                output / "predictions.jsonl"
            ):
                raise ValueError("completed prediction identity changed")
            print(f"Already complete: {model_id}", flush=True)
            return

        raw_path = output / "predictions.jsonl"
        rows = read_resume(
            raw_path,
            records,
            model_id=model_id,
            checkpoint_sha256=job["checkpoint_artifact"]["sha256"],
        )
        predictor, native_multi_image = load_predictor(job)
        if stop_after is not None and not (len(rows) < stop_after <= len(records)):
            raise ValueError("stop-after must exceed the resumed prefix and not exceed Test size")
        target_count = len(records) if stop_after is None else stop_after
        for position in range(len(rows), target_count):
            record = records[position]
            if native_multi_image:
                image_paths = [Path(path) for path in record["image_paths"]]
                grid_sha256 = None
            else:
                image_paths, grid_sha256 = grid_image(record, output / "grids")
            prediction = predictor(record, image_paths)
            row = {
                "sample_id": record["sample_id"],
                "question_id": record["question_id"],
                "dataset": record["dataset"],
                "split": record["split"],
                "task_category": record["task_category"],
                "answer_mode": record["answer_mode"],
                "prediction": str(prediction).strip(),
                "model_id": model_id,
                "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
                "grid_sha256": grid_sha256,
            }
            append_jsonl(raw_path, row)
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == target_count:
                atomic_json(
                    output / "status.json",
                    {
                        "status": "RUNNING",
                        "identity": identity,
                        "completed_predictions": len(rows),
                        "total_predictions": len(records),
                        "parameter_updates": 0,
                        "formal_prefix_pause": stop_after is not None,
                    },
                )
                print(f"{model_id} evaluated={len(rows)}/{len(records)}", flush=True)
        if stop_after is not None:
            print(f"PAUSED_AFTER_REGISTERED_PREFIX {model_id} {len(rows)}", flush=True)
            return
        atomic_json(
            complete,
            {
                "status": "PREDICTIONS_COMPLETE",
                "identity": identity,
                "sample_count": len(rows),
                "predictions_sha256": digest(raw_path),
                "parameter_updates": 0,
            },
        )


def finalize_job(lock: dict[str, Any], lock_sha256: str, model_id: str) -> None:
    from agrimoe.data.formal import RetainedEvaluationDataset
    from agrimoe.evaluation.formal_runner import _prediction_row, from_retained_sample
    from agrimoe.evaluation.formal_vlm import score_prediction_rows
    from scripts.external_compound_identity import for_scoring_rows

    job = lock["jobs"][model_id]
    output = resolve(job["output"])
    raw_path = output / "predictions.jsonl"
    complete_path = output / "predictions_complete.json"
    complete = json.loads(complete_path.read_text())
    if complete.get("sample_count") != int(lock["sample_count"]):
        raise ValueError("cannot finalize incomplete single-run predictions")
    if complete.get("predictions_sha256") != digest(raw_path):
        raise ValueError("single-run predictions changed before finalization")
    test_job = load_test_job(lock)
    predictions = read_resume(
        raw_path,
        test_job["records"],
        model_id=model_id,
        checkpoint_sha256=job["checkpoint_artifact"]["sha256"],
    )

    samples = []
    for entry in lock["manifests"]:
        dataset = RetainedEvaluationDataset(
            checked(entry),
            expected_manifest_sha256=entry["sha256"],
            verify_image_hashes=True,
        )
        samples.extend(from_retained_sample(sample) for sample in dataset)
    if len(samples) != len(predictions):
        raise ValueError("retained references and predictions differ in length")
    rows = []
    for position, (sample, prediction) in enumerate(zip(samples, predictions)):
        expected = (sample.dataset, sample.split, sample.question_id)
        observed = tuple(prediction[key] for key in ("dataset", "split", "question_id"))
        if observed != expected:
            raise ValueError(f"finalization identity drift at row {position}")
        row = _prediction_row(sample, prediction["prediction"], model_id=model_id)
        row["grid_sha256"] = prediction.get("grid_sha256")
        rows.append(row)
    scoring_rows = for_scoring_rows(rows)
    metrics = {
        key: value
        for key, value in score_prediction_rows(scoring_rows).items()
        if key != "per_sample"
    }
    metrics["by_dataset"] = {}
    for dataset_name in sorted({row["dataset"] for row in scoring_rows}):
        scored = score_prediction_rows(
            [row for row in scoring_rows if row["dataset"] == dataset_name]
        )
        metrics["by_dataset"][dataset_name] = {
            key: value for key, value in scored.items() if key != "per_sample"
        }
    report_path = output / "formal_test_summary.json"
    report = {
        "status": "EXTERNAL_SINGLE_RUN_RETAINED_COMPLETED",
        "identity": complete["identity"],
        "lock_sha256": lock_sha256,
        "model_id": model_id,
        "seed": SEED,
        "sample_count": len(rows),
        "metrics": metrics,
        "predictions_sha256": digest(raw_path),
        "policy_audit": {
            "single_adapted_run": True,
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_based_selection": False,
            "holdout_used": False,
            "raw_predictions_reference_free": True,
            "scoring_identity": ["dataset", "split", "question_id"],
        },
    }
    atomic_json(report_path, report)
    atomic_json(
        output / "completion.json",
        {
            "status": "COMPLETED",
            "model_id": model_id,
            "seed": SEED,
            "sample_count": len(rows),
            "formal_summary_sha256": digest(report_path),
            "predictions_sha256": digest(raw_path),
            "parameter_updates": 0,
        },
    )
    print(f"COMPLETED {model_id}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("build-job", "validate", "run", "finalize"), required=True
    )
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--model-id", choices=MODEL_IDS)
    parser.add_argument("--source-config", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--job-output", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--execution-gpu-uuid")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "build-job":
        if not args.source_config or not args.source_sha256 or not args.job_output:
            raise ValueError("build-job requires source config, SHA-256, and output")
        build_reference_free_job(
            args.source_config.resolve(), args.source_sha256, args.job_output.resolve()
        )
        return
    if not args.lock or not args.sha256:
        raise ValueError("validate/run/finalize require a Test lock and SHA-256")
    lock, lock_sha256 = load_lock(args.lock, args.sha256)
    load_test_job(lock)
    if args.mode == "validate":
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "models": list(MODEL_IDS),
                    "sample_count": lock["sample_count"],
                    "seed": SEED,
                },
                indent=2,
            )
        )
        return
    if not args.model_id:
        raise ValueError("run/finalize require --model-id")
    if args.mode == "run":
        run_job(
            lock,
            lock_sha256,
            args.model_id,
            stop_after=args.stop_after,
            execution_gpu_uuid=args.execution_gpu_uuid,
        )
    else:
        finalize_job(lock, lock_sha256, args.model_id)


if __name__ == "__main__":
    main()
