# AgriMoE 的 Agent 控制入口

本仓库是被研究的目标项目。工作流已迁到独立的同级控制仓库：

```text
../autoresearch/
├── AGENTS.md
├── program.md
├── workflow.json
├── plans/
└── docs/WORKFLOW.md
```

本机主入口：`/home/remote/lichen/code/AgriMoE/autoresearch/program.md`。
在当前对话中让Agent读取该文件即可，无需执行Markdown或另开Agent。
若只克隆了本源码仓库，控制仓库不会自动出现；需要另行取得配套工作流，
不要误用Karpathy原版GPT任务指令。GitHub中不会自动跟踪同级仓库的文件。

- 流程、计划和只读setup检查在控制仓库维护；此处不再复制program.md或计划模板。
- 模型、训练/评估代码、测试、正式 `configs/development/` 注册和实验摘要仍在本仓库维护。
- 任何操作继续遵守本仓库 `AGENTS.md` 和 `docs/VERSION_CONTROL.md`。
- 默认只做setup/CPU检查，不表示已授权GPU或正式评测。
- 数据/权重/缓存和历史输出不会随任一Git仓库自动恢复。

本项目已实现单步稳定性诊断入口，详见 `docs/AGRIMOE_UPDATE_STABILITY_RUNNER_20261019.md`；
CPU测试/资产校验不等于GPU已获授权或已验证。
