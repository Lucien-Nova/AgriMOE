"""Pre-forward amendment: deterministic original-case Train candidate representatives."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts import diagnose_agrimoe_crop_signal_v1 as base
from scripts import agrimoe_plant_answer_pack_v1 as science

RULE = "min_seed_sample_id_sha_raw_Train_answer_per_source_literal_entity"


def candidates_from_pack(pack):
    metadata = pack["metadata"]
    result = {}
    for source in science.SOURCES:
        choices = []
        for entity in metadata["selected_entities"][source]:
            rows = [r for r in metadata["train"] if r["source"] == source and r["entity"] == entity]
            base.require(len(rows) == 4 and all(science.entity_record(sample)["entity"] == entity
                         for sample in pack["train"] if science.sample_id(sample) in {r["sample_id"] for r in rows}),
                         "raw candidate entity differs")
            chosen = min(rows, key=lambda r: science.digest(science.SEED, r["sample_id"]))
            choices.append({"entity": entity, "answer": chosen["answer"], "donor_id": chosen["sample_id"],
                            "raw_answer_variants": sorted({r["answer"] for r in rows})})
        result[source] = choices
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    config = base.read(args.config)
    base.require(config.get("candidate_rule") == RULE, "candidate representative contract differs")
    base.candidates_from_pack = candidates_from_pack
    (base.prepare if args.mode == "prepare" else base.run)(config)


if __name__ == "__main__": main()
