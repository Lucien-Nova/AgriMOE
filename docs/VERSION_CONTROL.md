# AgriMoE 版本管理与实验结果保存

## 范围与起点
本仓库对应服务器项目 `/home/remote/lichen/code/AgriMoE/AgriMoE`。
首次提交是当前状态快照，不是对历史每次修改的重建。
项目外的数据、DOFA/GFM源码、预训练权重等依赖须另行配置，不包含在此仓库。

正常跟踪 agrimoe、scripts、configs、tests、docs 和项目构建文件。
outputs/logs、数据、权重、缓存、预测全文、references及凭证不提交。
`experiment_snapshots/` 是 outputs 各实验目录第一层源码、config.json、protocol.md、
FINDINGS.md 的复制件；manifest记录原相对路径与SHA256。它不移动或更改冻结原件，
不等于备份了所有实验产物，也不意味着将snapshot目录作为原脚本直接执行。
许多入口绑定原outputs路径/外部权重；复现须恢复这些依赖和原目录并核验哈希。
`experiment_results/` 保存精选标量结果与源报告哈希，不包含逐样本答案或预测。

## 后续工作流
1. 每个独立修复使用一个分支或一组小提交，先运行相关测试。
2. 用 `git diff` 审查；只添加明确的代码/配置/文档，不强制添加整个outputs。
3. 注册实验时记录 `git rev-parse HEAD`，确保源码已提交且工作区干净。
4. 实验完成后另提交指标摘要、审计状态和原报告/权重SHA256；失败也记录。
5. 使用普通push，不force-push覆盖历史。Git只保存已提交内容，不自动保存每次编辑。

```bash
git status --short
git diff
git add <明确的源码、配置、测试、报告路径>
git commit -m "fix: describe one bounded repair"
git push origin main
```

## 存储清理
Git忽略大文件并不会删除它们，也不构成大文件备份。
先清点待删除路径和预计空间，再清理被确认无用的中间文件。保留结果应至少包括
实验代码/配置、结果报告、审计、seal、manifest及必要的预测证据；只留一个分数
会失去重新评分与验证能力。
冻结报告引用的checkpoint、当前最佳/继续训练起点、仍运行任务使用的资产暂不删。
若决定仅保留结果、删除所有权重，必须明确接受无法恢复或继续训练这些模型；
删除/迁移权重还会令绑定其原路径与SHA的旧snapshot审计无法原样通过。
