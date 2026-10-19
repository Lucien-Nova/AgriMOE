"""Run the unchanged full-cohort scorer with explicitly audited mixed-protocol lineage."""

import argparse
import json
from pathlib import Path

from scripts import aggregate_w35_development_comparison as base
from scripts.queue_w35_single_image_recovery import PARENT_SHA, validate_recovery
from scripts.run_w35_external_development import MODELS, checked, digest, resolve


def completion_identity(output, identity, *, qwen_output, protocol_sha):
    if identity["config_sha256"] != protocol_sha:
        raise ValueError("Unexpected recovery protocol identity")
    if identity["model_id"] != MODELS[0]:
        return identity
    if output.resolve() != qwen_output.resolve():
        raise ValueError("Unexpected Qwen lineage substitution")
    return {"config_sha256": PARENT_SHA, "model_id": MODELS[0]}


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args, _ = parser.parse_known_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Recovered reporting config hash mismatch")
    reporting = json.loads(args.config.read_text())
    external = json.loads(checked(reporting["external_protocol"]).read_text())
    validate_recovery(external)
    original_check = base.result_after_completion
    original_render = base.render_markdown

    def check(output, *, status, identity, count):
        if identity["model_id"] == MODELS[0]:
            validate_recovery(external)
        identity = completion_identity(
            output, identity, qwen_output=resolve(external["models"][MODELS[0]]["output"]),
            protocol_sha=reporting["external_protocol"]["sha256"],
        )
        return original_check(output, status=status, identity=identity, count=count)

    def render(*values):
        return original_render(*values) + (
            "\n## 工程恢复与协议来源\n\n"
            "Qwen 沿用 v3 完整结果，未重复推理；LLaVA、GeoChat、SkySenseGPT 使用 v4 "
            "隔离单图序列化。415 条 CDDM 输入自带开头 `<image>`，原入口重复添加造成 "
            "LLaVA 越界；修复复用已有占位符，原问题文本、图像、生成上限及权重均未改变。"
            "LLaVA 前 1,203 条经全量原生文本/token 一致性审计后继承，余下续跑。"
            "旧失败产物保留；本修订基于输入错误而非指标选择。不同模型对图像标记的原生"
            "序列化仍有差异，不宣称 token 序列相同。来源与哈希见冻结 external_protocol。\n"
        )

    base.result_after_completion = check
    base.render_markdown = render
    base.main()


if __name__ == "__main__":
    main()
