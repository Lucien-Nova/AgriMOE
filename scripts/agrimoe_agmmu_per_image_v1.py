"""Use frozen 224px RGB encoding on each image of an AgMMU question."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d

ROOT = Path(__file__).resolve().parents[1]


def prepare(config, root):
    from scripts.run_agmmu_background_probe_v1 import read_jsonl

    prior = d.checked(ROOT, config["background_prepared"])
    prepared = d.read(prior)
    baseline_cases = d.read(
        d.checked(
            prior.parent,
            {
                "path": "private_cases.json",
                "sha256": prepared["case_sha256"],
            },
        )
    )
    rows = []
    models = set()
    for spec in config["background_receipts"]:
        path = d.checked(ROOT, spec)
        receipt = d.read(path)
        models.add(receipt["model_sha256"])
        shard = read_jsonl(
            d.checked(
                path.parent,
                {
                    "path": "private_predictions.jsonl",
                    "sha256": receipt["prediction_sha256"],
                },
            )
        )
        d.require(
            receipt["status"] == "COMPLETE" and len(shard) == receipt["sample_count"],
            "Complete sealed background arm",
        )
        rows.extend(shard)
    by_id = {row["sample_id"]: row for row in rows}
    d.require(
        len(models) == 1
        and len(rows) == len(by_id) == len(baseline_cases) == 768
        and set(by_id) == {row["sample_id"] for row in baseline_cases},
        "Complete background baseline",
    )

    manifest = d.read(d.checked(ROOT, config["retained_manifest"]))["records"]
    entries = {str(row["question_id"]): row for row in manifest}
    annotations = {
        str(row["faq-id"]): row for row in d.read(d.checked(ROOT, config["annotations"]))
    }
    d.require(len(entries) == 768, "Frozen manifest size")
    multi = []
    for case in baseline_cases:
        sample_id = case["sample_id"]
        key = sample_id.rsplit("::", 1)[1]
        images = entries[key]["images"]
        if len(images) <= 1:
            continue
        source = annotations[key]
        options = [str(option).strip() for option in source["options"]]
        answer = source["answer"].strip()
        prediction = by_id[sample_id]
        d.require(
            options.count(answer) == 1 and [r["index"] for r in images] == list(range(len(images))),
            "Unique source option and original image order",
        )
        for image in images:
            d.checked(ROOT, {"path": image["path"], "sha256": image["sha256"]})
        multi.append(
            {
                **case,
                "baseline": prediction["prediction"],
                "background_prompt_sha256": prediction["prompt_sha256"],
                "reference_letter": "ABCD"[options.index(answer)],
                "source_answer": answer,
                "image_paths": [image["path"] for image in images],
            }
        )
    d.require(len(multi) == config["sample_count"], "Exact retained multi-image cohort")
    d.write(root / "private_cases.json", multi)
    d.write(
        root / "prepared.json",
        {
            **prepared,
            "case_sha256": d.digest(root / "private_cases.json"),
            "background_model_sha256": models.pop(),
        },
    )


class PerImageEncoder:
    def __init__(self, config, cache_audit, device):
        from agrimoe.data import MultimodalCollator
        from scripts.build_agrimoe_track_b_formal_test_cache import _build_visual_tokenizer
        from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

        audit = d.read(d.checked(ROOT, cache_audit))["provenance"]
        protocol = d.read(d.checked(ROOT, audit["protocol"]))
        for name in ("dofa_checkpoint", "stage1_checkpoint"):
            spec = audit["runtime"][name]
            protocol["runtime"][name] = str(d.checked(ROOT, spec))
        protocol["runtime"]["dofa_source_root"] = config["dofa_source_root"]
        self.tokenizer = _build_visual_tokenizer(protocol, device)
        self.collator = MultimodalCollator(variable_bands="pad")
        self.device = device
        self.initial_sha256 = fingerprint(self.tokenizer.state_dict())
        d.require(
            not self.tokenizer.training
            and not any(p.requires_grad for p in self.tokenizer.parameters()),
            "Frozen Stage-1 encoder",
        )

    def encode(self, sample, record, case):
        import torch

        from agrimoe.data import UnifiedAgriSample
        from scripts.build_agrimoe_track_b_formal_test_cache import _contact_sheet

        wavelengths = torch.tensor(self.tokenizer.RGB_WAVELENGTHS_UM, dtype=torch.float32)
        images = [
            UnifiedAgriSample(
                sample_id=f"{case['sample_id']}/image/{index}",
                rgb=_contact_sheet((Path(path),)),
                wavelengths={"rgb": wavelengths},
                sensor_id=f"{record['dataset']}-RGB-contact-sheet",
                scale_id=record["split"],
                pair_id=case["sample_id"],
            )
            for index, path in enumerate(case["image_paths"])
        ]
        with torch.no_grad():
            visual = self.tokenizer(self.collator(images).to(self.device))
        mask = visual.mask
        original_count = len(sample.stage2.visual_tokens)
        d.require(
            mask.sum(dim=1).tolist() == [original_count] * len(images),
            "Keep all independently encoded spatial tokens",
        )
        return replace(
            sample,
            stage2=replace(
                sample.stage2,
                visual_tokens=visual.tokens[mask].float().cpu(),
                modality_ids=visual.modality_ids[mask].cpu(),
                token_type_ids=visual.token_type_ids[mask].cpu(),
                token_wavelengths=visual.wavelengths[mask].float().cpu(),
            ),
        )

    def verify_frozen(self):
        from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

        d.require(
            fingerprint(self.tokenizer.state_dict()) == self.initial_sha256,
            "Stage-1 weights remained frozen",
        )
