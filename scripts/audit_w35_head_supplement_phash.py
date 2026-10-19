#!/usr/bin/env python3
"""CPU perceptual audit of local Agri-LLaVA supplement; not a model confirmation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.audit_w35_head_confirmation_pool import check, visual_hash
from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def run(config, sha):
    from scripts.audit_uft_r2s_w24_perceptual_overlap import BKTree

    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    prior = json.loads(check(config["registry"]).read_text())["records"]
    history = {r["image_sha256"]: r["canonical_image_path"] for r in prior}
    exact = json.loads(check(config["exact_capacity"]).read_text())
    unresolved = set()
    for spec in exact["history_sources"]:
        p = check(spec)
        for r in json.loads(p.read_text()).get("records", []):
            h = r.get("image_sha256") if isinstance(r, dict) else None
            if not h or h in history:
                continue
            path = r.get("image_path") or r.get("canonical_image_path")
            if path and Path(path).is_file():
                history[h] = str(Path(path).resolve())
            else:
                unresolved.add(h)
    unresolved -= set(history)
    if unresolved:
        raise RuntimeError("Historical image path coverage incomplete")
    candidates = json.loads(check(config["supplement_public"]).read_text())["records"]
    tree = BKTree()
    hist_rows = []
    write_json(
        output / "state.json",
        {"phase": "HASHING_HISTORICAL_IMAGES_CPU", "total": len(history), "model_forwards": 0},
    )
    print("HISTORY_IMAGE_COUNT", len(history), flush=True)
    items = sorted(history.items())
    with (output / "historical_perceptual_hashes.jsonl").open("x") as f:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, row in enumerate(pool.map(lambda item: visual_hash(item[1], item[0]), items)):
                hist_rows.append(row)
                tree.add(row["phash"], i)
                tree.add(row["mirror_phash"], i)
                f.write(json.dumps(row) + "\n")
                if (i + 1) % 2000 == 0:
                    f.flush()
                    print("PHASH_HISTORY", i + 1, len(items), flush=True)
                    write_json(
                        output / "state.json",
                        {
                            "phase": "HASHING_HISTORICAL_IMAGES_CPU",
                            "completed": i + 1,
                            "total": len(items),
                            "model_forwards": 0,
                        },
                    )
    safe = []
    near = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(lambda r: visual_hash(r["path"], r["image_sha256"]), candidates):
            matches = tree.query(row["phash"], 4)
            if matches:
                distance, index = min(matches)
                near.append(
                    {
                        **row,
                        "nearest_distance": distance,
                        "matched_history_sha256": hist_rows[index]["image_sha256"],
                    }
                )
            else:
                safe.append(row)
    write_json(output / "unused_perceptual_safe_images.json", {"records": safe})
    write_json(output / "near_history_images.json", {"records": near})
    result = {
        "status": "W35_HEAD_SUPPLEMENT_PHASH_AUDITED",
        "supplement_exact_unused_images": len(candidates),
        "historical_image_count": len(history),
        "perceptual_safe_images": len(safe),
        "near_history_images": len(near),
        "radius": 4,
        "mirror_screened": True,
        "model_forwards": 0,
        "labels_used": False,
        "annotation_applicability_passed": False,
        "not_a_confirmation_cohort": True,
        "config_sha256": sha,
        "phash_limit": "Close pHashes are heuristics, not proof of same specimen",
    }
    write_json(output / "audit_report.json", result)
    write_json(output / "state.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Supplement audit protocol changed")
    c = json.loads(args.config.read_text())
    if (
        c.get("status") != "W35_HEAD_SUPPLEMENT_CPU_AUDIT_REGISTERED"
        or c.get("test_allowed") is not False
    ):
        raise PermissionError("CPU-only image audit required")
    for entry in c["implementation"]:
        check(entry)
    run(c, args.sha256)


if __name__ == "__main__":
    main()
