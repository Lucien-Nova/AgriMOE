"""Post-seal Development summary for the three formal residual seeds."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from scripts import agrimoe_formal_residual_v1 as contract
from scripts.audit_agrimoe_direct_residual_formal_v1 import audit


def compact_metrics(metrics):
    """Never put row-level predictions, parsed references or labels in the summary."""
    if isinstance(metrics, dict):
        return {k: compact_metrics(v) for k, v in metrics.items() if k != "per_sample"}
    return metrics


def _rows(predictions, references, group):
    result = []
    for prediction, reference in zip(predictions[group], references):
        contract.require(
            prediction["sample_id"] == reference["sample_id"], "Prediction/reference identity"
        )
        result.append({**reference, "prediction": prediction["prediction"]})
    return result


def aggregate(config, config_path, run_root, output):
    contract.validate(config)
    contract.require(contract.read(config_path) == config, "Aggregate configuration mismatch")
    contract.require(
        run_root == contract.ROOT / config["output_root"], "Registered run root required"
    )
    contract.require(
        output == run_root / "development_summary.json" and not output.exists(),
        "Fixed fresh aggregate output required",
    )
    config_sha = contract.digest(config_path)
    audits = [
        audit(config, trial, run_root / trial["trial_id"], config_sha) for trial in config["trials"]
    ]
    summaries = []
    for trial, report in zip(config["trials"], audits):
        trial_dir = run_root / trial["trial_id"]
        predictions = contract.read(trial_dir / "private_predictions.json")
        references = contract.read(trial_dir / "private_references.json")
        from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

        metrics = {
            group: compact_metrics(grouped_metrics(_rows(predictions, references, group)))
            for group in contract.GROUPS
        }
        summaries.append({"trial": trial, "audit": report, "metrics": metrics})
    # Do not select a seed. The aggregate retains every registered seed.
    contract.require(len(summaries) == 3, "All formal seeds are required")
    result = {
        "schema": "agrimoe.direct_residual_formal_development.v1",
        "status": "FORMAL_DEVELOPMENT_SUMMARY_COMPLETE",
        "config_sha256": config_sha,
        "sample_count": 2283,
        "formal_train_count": 23999,
        "development_partition": "calibration",
        "development_historically_consumed": True,
        "independent_confirmation": False,
        "test_native_accessed": False,
        "seeds": summaries,
        "across_seed_primary": {
            group: {
                metric: {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
                for metric in ("macro_dataset_task", "macro_answer_mode", "micro")
                for values in [[s["metrics"][group]["primary"][metric] for s in summaries]]
            }
            for group in contract.GROUPS
        },
        "promote": False,
        "claim_sota": False,
    }
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = contract.read(args.config)
    aggregate(config, args.config.resolve(), args.runs.resolve(), args.output.resolve())
    print("FORMAL_DEVELOPMENT_SUMMARY_COMPLETE: 2283 rows x 3 sealed seeds")


if __name__ == "__main__":
    main()
