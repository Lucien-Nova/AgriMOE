#!/usr/bin/env python3
"""Prepare and finalize a label-blind review of W24 pHash candidate pairs."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFile, ImageOps

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w24_progressive_unfreeze as w24

EXPECTED_STATUS = "W24_PERCEPTUAL_OVERLAP_LABEL_BLIND_REVIEW_PREREGISTERED"
EXPECTED_AUDIT_STATUS = "W24_PERCEPTUAL_OVERLAP_AUDIT_REVIEW_REQUIRED"
DECISIONS = {"distinct_scene", "same_or_derived", "uncertain"}

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("prepare", "finalize"), required=True)
    parser.add_argument("--decisions-sha256")
    return parser.parse_args()


def _verify(specification: dict[str, Any], label: str) -> Path:
    path = w24.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return path


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W24 perceptual-review protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize label-blind perceptual review")
    boundary = protocol.get("data_boundary", {})
    if boundary.get("image_pairs_only") is not True:
        raise ValueError("perceptual review must expose only candidate image pairs")
    if boundary.get("questions_or_answers_exposed") is not False:
        raise ValueError("perceptual review cannot expose questions or answers")
    if boundary.get("model_forwards") != 0 or boundary.get("test_forwards") != 0:
        raise ValueError("perceptual review cannot authorize model or Test forwards")

    artifact_audit = {
        name: {"path": str(_verify(specification, name)), "sha256": specification["sha256"]}
        for name, specification in protocol["artifacts"].items()
    }
    source_path = Path(artifact_audit["perceptual_audit_result"]["path"])
    source = json.loads(source_path.read_text())
    pair_count = int(protocol["review"]["pair_count"])
    if (
        source.get("status") != EXPECTED_AUDIT_STATUS
        or int(source.get("summary", {}).get("candidate_pair_count", -1)) != pair_count
        or len(source.get("candidates", [])) != pair_count
    ):
        raise ValueError("perceptual-review source is not the frozen candidate set")
    policy = source.get("policy_audit", {})
    if policy.get("model_forwards") != 0 or policy.get("test_forwards") != 0:
        raise ValueError("perceptual-review source crossed the registered boundary")

    relative = "scripts/prepare_uft_r2s_w24_perceptual_review.py"
    implementation_path = w24.CODE_ROOT / relative
    expected_implementation = protocol["implementation_sha256"][relative]
    if sha256_file(implementation_path) != expected_implementation:
        raise ValueError("perceptual-review implementation changed")
    paths = {
        name: w24.resolve_workspace_path(value)
        for name, value in protocol["execution"].items()
        if name in {"sheet_root", "sheet_manifest", "decision_template", "decisions", "result"}
    }
    if set(paths) != {
        "sheet_root",
        "sheet_manifest",
        "decision_template",
        "decisions",
        "result",
    }:
        raise ValueError("perceptual-review output paths are incomplete")
    if args.mode == "prepare":
        if args.decisions_sha256 is not None:
            raise ValueError("prepare mode does not accept a decisions SHA-256")
        occupied = [
            paths[name]
            for name in ("sheet_root", "sheet_manifest", "decision_template", "result")
            if paths[name].exists()
        ]
        if occupied:
            raise FileExistsError(f"refusing to overwrite perceptual-review output: {occupied[0]}")
    else:
        if not args.decisions_sha256:
            raise ValueError("finalize mode requires --decisions-sha256")
        if paths["result"].exists():
            raise FileExistsError(
                f"refusing to overwrite perceptual-review result: {paths['result']}"
            )
        for name in ("sheet_manifest", "decision_template", "decisions"):
            if not paths[name].is_file():
                raise FileNotFoundError(paths[name])

    audit = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "artifacts": artifact_audit,
        "implementation": {
            "path": str(implementation_path.resolve()),
            "sha256": expected_implementation,
        },
        "execution_paths": {name: str(path) for name, path in paths.items()},
    }
    return protocol, audit, source


def build_review_template(
    candidates: list[dict[str, Any]], *, protocol_sha256: str, source_sha256: str
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "status": "W24_PERCEPTUAL_REVIEW_DECISIONS_PENDING",
        "protocol_sha256": protocol_sha256,
        "source_sha256": source_sha256,
        "allowed_decisions": sorted(DECISIONS),
        "pairs": [
            {
                "pair_id": f"pair_{index:04d}",
                "decision": None,
                "notes": "",
            }
            for index, _candidate in enumerate(candidates)
        ],
        "policy_audit": {
            "candidate_pair_count": len(candidates),
            "dataset_labels_exposed": False,
            "question_or_answer_fields_exposed": False,
            "model_forwards": 0,
            "test_forwards": 0,
        },
    }


def _read_locator(locator: str) -> Image.Image:
    if "::" in locator:
        archive_path, member = locator.split("::", 1)
        with zipfile.ZipFile(archive_path) as archive:
            payload = archive.read(member)
        stream = io.BytesIO(payload)
        with Image.open(stream) as image:
            return ImageOps.exif_transpose(image).convert("RGB").copy()
    with Image.open(locator) as image:
        return ImageOps.exif_transpose(image).convert("RGB").copy()


def _fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    resampling = getattr(Image, "Resampling", Image)
    resized = ImageOps.contain(image, size, resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    left = (size[0] - resized.width) // 2
    top = (size[1] - resized.height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def render_sheets(
    candidates: list[dict[str, Any]],
    *,
    sheet_root: Path,
    columns: int,
    rows: int,
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    if min(columns, rows, image_width, image_height) <= 0:
        raise ValueError("perceptual-review sheet dimensions must be positive")
    sheet_root.mkdir(parents=True, exist_ok=False)
    panel_width = image_width * 2 + 16
    panel_height = image_height + 36
    pairs_per_sheet = columns * rows
    pages = []
    for page_index, start in enumerate(range(0, len(candidates), pairs_per_sheet)):
        selected = candidates[start : start + pairs_per_sheet]
        page = Image.new(
            "RGB", (columns * panel_width, rows * panel_height), (232, 232, 232)
        )
        draw = ImageDraw.Draw(page)
        pair_ids = []
        for local_index, candidate in enumerate(selected):
            pair_index = start + local_index
            pair_id = f"pair_{pair_index:04d}"
            pair_ids.append(pair_id)
            column = local_index % columns
            row = local_index // columns
            left = column * panel_width
            top = row * panel_height
            training = _fit(
                _read_locator(str(candidate["training"]["locator"])),
                (image_width, image_height),
            )
            formal = _fit(
                _read_locator(str(candidate["formal"]["locator"])),
                (image_width, image_height),
            )
            page.paste(training, (left, top + 28))
            page.paste(formal, (left + image_width + 16, top + 28))
            draw.text((left + 4, top + 6), f"{pair_id}   T", fill="black")
            draw.text((left + image_width + 20, top + 6), "F", fill="black")
        page_path = sheet_root / f"page_{page_index:03d}.jpg"
        page.save(page_path, format="JPEG", quality=92, subsampling=0)
        pages.append(
            {
                "page": page_index,
                "path": str(page_path.resolve()),
                "sha256": sha256_file(page_path),
                "pair_ids": pair_ids,
            }
        )
    return {
        "format_version": 1,
        "pair_count": len(candidates),
        "page_count": len(pages),
        "pairs_per_page": pairs_per_sheet,
        "layout": {
            "columns": columns,
            "rows": rows,
            "image_width": image_width,
            "image_height": image_height,
            "left_image": "anonymous training-side image T",
            "right_image": "anonymous formal-side image F",
        },
        "pages": pages,
        "policy_audit": {
            "dataset_labels_rendered": False,
            "paths_rendered": False,
            "questions_or_answers_rendered": False,
            "model_forwards": 0,
            "test_forwards": 0,
        },
    }


def validate_decisions(
    decisions: dict[str, Any],
    *,
    protocol_sha256: str,
    source_sha256: str,
    pair_count: int,
) -> list[dict[str, Any]]:
    if (
        decisions.get("protocol_sha256") != protocol_sha256
        or decisions.get("source_sha256") != source_sha256
    ):
        raise ValueError("perceptual-review decisions have the wrong frozen identity")
    rows = list(decisions.get("pairs", []))
    expected_ids = [f"pair_{index:04d}" for index in range(pair_count)]
    if [str(row.get("pair_id")) for row in rows] != expected_ids:
        raise ValueError("perceptual-review decisions do not cover the frozen pair order")
    invalid = [
        row["pair_id"] for row in rows if str(row.get("decision")) not in DECISIONS
    ]
    if invalid:
        raise ValueError(f"perceptual-review decision is missing or invalid: {invalid[0]}")
    return rows


def summarize_decisions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(row["decision"]) for row in rows)
    flagged = [
        str(row["pair_id"])
        for row in rows
        if row["decision"] in {"same_or_derived", "uncertain"}
    ]
    return {
        "decision_counts": {name: int(counts.get(name, 0)) for name in sorted(DECISIONS)},
        "flagged_pair_count": len(flagged),
        "flagged_pair_ids": flagged,
        "all_pairs_reviewed": len(rows) == sum(counts.values()),
        "gate_passed": bool(rows) and not flagged,
    }


def prepare(protocol: dict[str, Any], audit: dict[str, Any], source: dict[str, Any]) -> None:
    candidates = list(source["candidates"])
    paths = {name: Path(value) for name, value in audit["execution_paths"].items()}
    review = protocol["review"]
    sheet_manifest = render_sheets(
        candidates,
        sheet_root=paths["sheet_root"],
        columns=int(review["sheet_columns"]),
        rows=int(review["sheet_rows"]),
        image_width=int(review["image_width"]),
        image_height=int(review["image_height"]),
    )
    atomic_write_json(paths["sheet_manifest"], sheet_manifest)
    template = build_review_template(
        candidates,
        protocol_sha256=audit["protocol"]["sha256"],
        source_sha256=audit["artifacts"]["perceptual_audit_result"]["sha256"],
    )
    atomic_write_json(paths["decision_template"], template)
    print(
        json.dumps(
            {
                "status": template["status"],
                "pair_count": len(candidates),
                "page_count": sheet_manifest["page_count"],
                "sheet_manifest": {
                    "path": str(paths["sheet_manifest"]),
                    "sha256": sha256_file(paths["sheet_manifest"]),
                },
                "decision_template": {
                    "path": str(paths["decision_template"]),
                    "sha256": sha256_file(paths["decision_template"]),
                },
                "policy_audit": sheet_manifest["policy_audit"],
            },
            indent=2,
        )
    )


def finalize(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    audit: dict[str, Any],
    source: dict[str, Any],
) -> None:
    paths = {name: Path(value) for name, value in audit["execution_paths"].items()}
    observed_decisions_sha = sha256_file(paths["decisions"])
    if observed_decisions_sha != args.decisions_sha256:
        raise ValueError("perceptual-review decisions SHA-256 mismatch")
    decisions = json.loads(paths["decisions"].read_text())
    rows = validate_decisions(
        decisions,
        protocol_sha256=audit["protocol"]["sha256"],
        source_sha256=audit["artifacts"]["perceptual_audit_result"]["sha256"],
        pair_count=int(protocol["review"]["pair_count"]),
    )
    summary = summarize_decisions(rows)
    by_id = {row["pair_id"]: row for row in rows}
    candidates = list(source["candidates"])
    flagged = [
        {
            "pair_id": pair_id,
            "decision": by_id[pair_id]["decision"],
            "notes": str(by_id[pair_id].get("notes", "")),
            "candidate": candidates[int(pair_id.rsplit("_", 1)[1])],
        }
        for pair_id in summary["flagged_pair_ids"]
    ]
    report = {
        "format_version": 1,
        "scope": "W24 label-blind perceptual-overlap candidate-pair review",
        "status": (
            "W24_PERCEPTUAL_OVERLAP_LABEL_BLIND_REVIEW_PASSED"
            if summary["gate_passed"]
            else "W24_PERCEPTUAL_OVERLAP_LABEL_BLIND_REVIEW_FAILED"
        ),
        "audit": audit,
        "sheet_manifest": {
            "path": str(paths["sheet_manifest"]),
            "sha256": sha256_file(paths["sheet_manifest"]),
        },
        "decisions": {
            "path": str(paths["decisions"]),
            "sha256": observed_decisions_sha,
        },
        "summary": summary,
        "flagged_pairs": flagged,
        "policy_audit": {
            "pair_count": len(rows),
            "questions_or_answers_exposed": False,
            "automatic_sample_removal": False,
            "model_forwards": 0,
            "test_forwards": 0,
            "parameter_updates": 0,
        },
    }
    atomic_write_json(paths["result"], report)
    print(json.dumps({"status": report["status"], "summary": summary}, indent=2))


def main() -> None:
    args = parse_args()
    protocol, audit, source = load_protocol(args)
    if args.mode == "prepare":
        prepare(protocol, audit, source)
    else:
        finalize(args, protocol, audit, source)


if __name__ == "__main__":
    main()
