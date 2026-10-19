"""Registered CPU-only score probe; neither a deployable donor policy nor final acceptance."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from scripts import evaluate_w35_visual_dependence as source
from scripts import w35_candidate_visual_debias as probe
from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge

SOURCE_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_visual_dependence_gpu2_v1.json"
SOURCE_SHA = "8fcee59d1f166d4f4d6f45808145835e7a57d29172f6f156723aaa5524f36498"
SOURCE_OUT = ROOT / "outputs/w35_visual_dependence_20260907_v1"
SOURCE_RESULT_SHA = "105467c7fd0bcef16174ae490f731cc30eb7263d0b70795024a6c1233292e98a"
ZERO_WORK = {
    "new_model_forwards": 0,
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}


def load_registration(path: Path, digest: str) -> tuple[dict, dict, dict]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("CPU-only visibility required")
    c = source.read_bound({"path": str(path), "sha256": digest})
    source.require_fields(
        c,
        {
            "status": "TRAIN_CANDIDATE_VISUAL_DEBIAS_REGISTERED",
            "sample_count": 332,
            "cases": source.CASES,
            "variants": probe.VARIANTS,
            "alpha": 1,
            "formula": "matched_score - donor_score",
            "donor_condition": source.CONDITIONS[1],
            "tie_break": "first_original_candidate_index",
            "automatic_promotion": False,
            "automatic_training": False,
            **ZERO_WORK,
        },
        "Fixed CPU score probe",
    )
    if (
        checked(c["source_config"]).resolve() != SOURCE_CONFIG
        or c["source_config"]["sha256"] != SOURCE_SHA
        or c["source_result"]["sha256"] != SOURCE_RESULT_SHA
    ):
        raise ValueError("Only the completed fixed visual-dependence source is permitted")
    required = {
        Path(__file__).resolve(),
        ROOT / "scripts/w35_candidate_visual_debias.py",
        ROOT / "tests/test_w35_candidate_visual_debias.py",
    }
    if not required <= source.check_implementation(c):
        raise ValueError("Probe implementation and tests must be bound")
    bound = source.load_registration(SOURCE_CONFIG, SOURCE_SHA, "cpu")
    documents = {}
    for key, filename in (
        ("source_result", "result.json"),
        ("source_completion", "completion.json"),
        ("source_cpu_audit", "cpu_audit.json"),
        ("donor_plan", "public_donor_plan.json"),
    ):
        if checked(c[key]).resolve() != SOURCE_OUT / filename:
            raise ValueError("Wrong source artifact path")
        documents[key] = source.read_bound(c[key])
    completion, result = documents["source_completion"], documents["source_result"]
    source.require_fields(
        completion,
        {
            "status": "COMPLETED",
            "config_sha256": SOURCE_SHA,
            "result_sha256": SOURCE_RESULT_SHA,
            "sample_count": 332,
            **source.ZERO_WORK,
            "automatic_promotion": False,
        },
        "Completed source",
    )
    expected_artifacts = {"gpu/resource_launch.json", "cpu_audit.json", "public_donor_plan.json"}
    for case in source.CASES:
        expected_artifacts.update(
            f"gpu/{case}_{suffix}"
            for suffix in (
                "identity.json",
                "result.json",
                "matched.jsonl",
                "train_fit_visual_replacement.jsonl",
            )
        )
    if set(completion["artifacts_sha256"]) != expected_artifacts:
        raise ValueError("Source completion digest coverage differs")
    for name, artifact_sha in completion["artifacts_sha256"].items():
        checked({"path": str(SOURCE_OUT / name), "sha256": artifact_sha})
    source.require_fields(
        result,
        {
            "status": "TRAIN_VISUAL_DEPENDENCE_COMPLETED",
            "config_sha256": SOURCE_SHA,
            "sample_count": 332,
            "conditions": source.CONDITIONS,
            "decoder_variant": "aligned_native",
            **source.ZERO_WORK,
            "automatic_promotion": False,
        },
        "Source result",
    )
    if set(result["cases"]) != set(source.CASES):
        raise ValueError("Source case coverage differs")
    expected_cases = {v["name"]: v for v in documents["source_cpu_audit"]["cases"]}
    for case in source.CASES:
        source.require_fields(
            result["cases"][case],
            {
                "case": expected_cases[case],
                "sample_count": 332,
                "parameters_unchanged": True,
                "buffers_unchanged": True,
                "matched_baseline_replayed_exactly": True,
                "model_collected": True,
            },
            "Frozen source case",
        )
    plans, donors = bound["plans"], documents["donor_plan"]
    if len(plans) != 332 or len(donors) != 332:
        raise ValueError("Complete public input/donor cohort required")
    for plan, donor in zip(plans, donors):
        source.require_fields(
            donor,
            {
                "target_sample_id": plan["sample_id"],
                "dataset": plan["dataset"],
                "task_category": plan["task_category"],
                "task_id": plan["task_id"],
                "answer_mode": plan["answer_mode"],
            },
            "Public donor order",
        )
        if (
            donor["target_group_id"] == donor["donor_group_id"]
            or donor["target_visual_sha256"] == donor["donor_visual_sha256"]
        ):
            raise ValueError("Donor must differ from the target image/group")
    output = (ROOT / c["output"]).resolve()
    if (
        ROOT / "outputs" not in output.parents
        or SOURCE_OUT == output
        or SOURCE_OUT in output.parents
        or output in SOURCE_OUT.parents
    ):
        raise ValueError("Output must be separate from frozen source artifacts")
    return c, bound, documents


def jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_public_barrier(out: Path, cases: dict, details: dict, config_sha: str) -> dict:
    if set(cases) != set(source.CASES) or set(details) != set(source.CASES):
        raise ValueError("Both fixed cases must finish before reference scoring")
    hashes = {}
    for case in source.CASES:
        if set(cases[case]) != set(probe.VARIANTS):
            raise ValueError("Both fixed variants required")
        for variant in probe.VARIANTS:
            rows = cases[case][variant]
            if (
                len(rows) != 332
                or len({r["sample_id"] for r in rows}) != 332
                or any(set(r) != probe.PUBLIC_FIELDS for r in rows)
            ):
                raise ValueError("Complete reference-free outputs required")
            path = out / f"{case}_{variant}_public.jsonl"
            jsonl(path, rows)
            hashes[path.name] = sha256(path)
        path = out / f"{case}_score_components.jsonl"
        jsonl(path, details[case])
        hashes[path.name] = sha256(path)
    barrier = {
        "status": "ALL_FIXED_PUBLIC_OUTPUTS_SAVED_BEFORE_SCORING",
        "config_sha256": config_sha,
        "cases": source.CASES,
        "variants": probe.VARIANTS,
        "sample_count": 332,
        "artifacts_sha256": hashes,
        **ZERO_WORK,
    }
    write_json(out / "public_output_barrier.json", barrier)
    return barrier


def read_references_after_barrier(
    out: Path, barrier: dict, documents: dict, public: dict
) -> list[str]:
    if json.loads((out / "public_output_barrier.json").read_text()) != barrier:
        raise ValueError("Missing/changed all-case public output barrier")
    for name, digest in barrier["artifacts_sha256"].items():
        checked({"path": str(out / name), "sha256": digest})
    references = None
    for case in source.CASES:
        for condition in source.CONDITIONS:
            path = SOURCE_OUT / "gpu" / f"{case}_{condition}.jsonl"
            checked(
                {
                    "path": str(path),
                    "sha256": documents["source_completion"]["artifacts_sha256"][
                        f"gpu/{path.name}"
                    ],
                }
            )
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if (
                len(rows) != 332
                or [{k: v for k, v in r.items() if k != "reference"} for r in rows]
                != public[case][condition]
            ):
                raise ValueError("Source scoring/public identity drift")
            current = [row["reference"] for row in rows]
            if any(not isinstance(v, str) for v in current):
                raise ValueError("Invalid source reference schema")
            if references is not None and references != current:
                raise ValueError("References differ across fixed source cases/conditions")
            references = current
    return references


def report_markdown(result: dict) -> str:
    lines = [
        "# AgriMoE 候选排序 matched−donor 固定探针",
        "",
        "> 仅复用历史 Train-monitor 缓存分数；不是完整 Development、Test 或可部署模型。",
        "",
        "## 固定公式与范围",
        "",
        "对原先有候选的全部样本固定使用 `matched_score - donor_score`（alpha=1），"
        "保持候选顺序，完全并列取原顺序首项；没有候选的路径逐字保留 matched 生成。"
        "两案例、两方案的全部公开输出保存并写入哈希屏障后，才加入参考答案计分。",
        "",
        "332条历史Train-monitor，22个dataset×task组；generation用token F1，"
        "其他模式用task-correct，组内均值后22组等权。不是普通准确率或独立泛化验证。",
        "",
        "| 权重 | 分数方案 | macro | generation F1 | short | choice | numeric | range |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in source.CASES:
        for variant in probe.VARIANTS:
            primary = result["cases"][case]["metrics"][variant]["primary"]
            modes = primary["answer_mode"]
            counts = [
                f"{round(modes[m] * n)}/{n}"
                for m, n in (("short", 109), ("choice", 4), ("numeric", 25), ("numeric_range", 16))
            ]
            lines.append(
                f"| {case} | {variant} | {primary['macro_dataset_task']:.9f} | "
                f"{modes['generation']:.9f} | " + " | ".join(counts) + " |"
            )
    lines += ["", "## 各案例工程筛选（均相对本案例 matched，不是最终gate）", ""]
    for case in source.CASES:
        value = result["cases"][case]
        lines.append(f"### {case}")
        lines.append("")
        for criterion, passed in value["screen"]["criteria"].items():
            lines.append(f"- {criterion}: {'通过' if passed else '不通过'}")
        lines += [
            f"- 有利诊断信号：{value['screen']['favorable_diagnostic_signal']}；不自动晋升或开训。",
            f"- 候选覆盖：{value['public_summary']['candidate_request_count']}/332；"
            f"输出改变：{value['public_summary']['prediction_changed_count']}条。",
            "",
            "| 数据集 | 原 matched | 固定差分 | 差值 |",
            "|---|---:|---:|---:|",
        ]
        for dataset, difference in value["difference"]["dataset"].items():
            control = value["metrics"]["matched"]["primary"]["dataset"][dataset]
            new = value["metrics"]["matched_minus_donor"]["primary"]["dataset"][dataset]
            lines.append(f"| {dataset} | {control:.9f} | {new:.9f} | {difference:+.9f} |")
        lines.append("")
    lines += [
        "## 解释边界与下一步",
        "",
        "- donor条件仍含另一张图的视觉信息，不等于纯语言先验；差分不是概率，"
        "也不能直接证明去除了非视觉偏置。弱差分还可能放大数值噪声。",
        "- 当前donor由全332目标一对一匹配得到，依赖整个目标队列；不是单请求部署规则。"
        "若出现有利信号，必须另行固定仅基于公开输入和Train-fit bank的独立donor规则，"
        "重新验证实际输出及额外推理成本，不直接拿本次输出作最终模型。",
        "- 本轮新增模型forwards、参数更新、Development/Test forwards均为0。"
        "部署若采用差分，每个候选请求还需一次donor候选打分；不能称部署零额外forward。",
        "- generation未改变，因此generation保持不是新方法提升证据。"
        "choice只有4条；历史monitor缺BigEarthNet task7/9，不能替代24组完整Development。",
        "- 不按样本/任务拼接两组权重，不扫alpha、donor或角色；没有正式最终冻结。",
        "- 原最终五gate不变：完整4867条/24组，RGB-common4683另报，"
        "macro≥0.42、generationF1≥0.4174573135829538、short≥0.3894736842105263；"
        "相对W28 cross-fitted控制任一mode下降≤0.02、任一dataset下降≤0.03。",
        "",
        "[固定输出屏障](public_output_barrier.json) · [完整结果](result.json) · "
        "[完成清单](completion.json)",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    c, bound, documents = load_registration(args.config, args.sha256)
    out = ROOT / c["output"]
    out.mkdir(parents=True, exist_ok=False)
    public, cases, details = {}, {}, {}
    for case in source.CASES:
        public[case] = {}
        for condition in source.CONDITIONS:
            filename = f"gpu/{case}_{condition}.jsonl"
            entry = {
                "path": str(SOURCE_OUT / filename),
                "sha256": documents["source_completion"]["artifacts_sha256"][filename],
            }
            public[case][condition] = source.baseline_rows(entry, bound["plans"])
        cases[case], details[case] = probe.transform_cohort(
            *(public[case][condition] for condition in source.CONDITIONS), expected_count=332
        )
    barrier = write_public_barrier(out, cases, details, args.sha256)
    references = read_references_after_barrier(out, barrier, documents, public)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    install_registered_bridge(checked(bound["frozen"]["runtime_snapshot"]))
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts.report_w35_lora_rollback import paired_scores, primary_difference

    result = {
        "status": "TRAIN_CANDIDATE_VISUAL_DEBIAS_COMPLETED",
        "config_sha256": args.sha256,
        "sample_count": 332,
        "source_result_sha256": SOURCE_RESULT_SHA,
        "all_case_public_output_barrier_before_scoring": True,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "cases": {},
        **ZERO_WORK,
        "automatic_promotion": False,
        "automatic_training": False,
    }
    for case in source.CASES:
        for condition in source.CONDITIONS:
            restored = [
                {**r, "reference": ref} for r, ref in zip(public[case][condition], references)
            ]
            if (
                common.grouped_metrics(restored)
                != documents["source_result"]["cases"][case]["metrics"][condition]
            ):
                raise ValueError("Original full source metrics failed exact CPU reproduction")
        metrics = {}
        for variant in probe.VARIANTS:
            scored = [{**r, "reference": ref} for r, ref in zip(cases[case][variant], references)]
            jsonl(out / f"{case}_{variant}_scored.jsonl", scored)
            metrics[variant] = common.grouped_metrics(scored)
        difference = primary_difference(
            metrics[probe.VARIANTS[1]]["primary"], metrics["matched"]["primary"]
        )
        result["cases"][case] = {
            "metrics": metrics,
            "difference": difference,
            "screen": probe.diagnostic_screen(difference),
            "paired": paired_scores(
                metrics["matched"]["overall"]["per_sample"],
                metrics[probe.VARIANTS[1]]["overall"]["per_sample"],
            ),
            "public_summary": probe.public_summary(details[case]),
        }
    # Bound sources/implementation must still be unchanged before sealing this CPU result.
    load_registration(args.config, args.sha256)
    write_json(out / "result.json", result)
    (out / "report.md").write_text(report_markdown(result))
    artifacts = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(
        out / "completion.json",
        {
            "status": "COMPLETED",
            "config_sha256": args.sha256,
            "sample_count": 332,
            "artifacts_sha256": artifacts,
            **ZERO_WORK,
            "automatic_promotion": False,
            "automatic_training": False,
        },
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "cases": {
                    case: {
                        "macro_difference": value["difference"]["macro_dataset_task"],
                        "screen": value["screen"],
                        "public_summary": value["public_summary"],
                    }
                    for case, value in result["cases"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
