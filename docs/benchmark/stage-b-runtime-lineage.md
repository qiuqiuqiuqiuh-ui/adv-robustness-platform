# Stage B 同环境聚合

Colab 队列应同时归档原始 `eval_report.json` 和 `evaluation-complete.json`。后者记录整段训练的 GPU 和软件沿革，并用 SHA-256 将最佳权重与评测报告绑定。

在正式同环境清单顶层设置 `require_runtime_lineage: true`。原始归档布局为 `<实验>/evaluation-<ID>/reports/eval_report.json`，脚本会从 `<实验>/evaluation-complete.json` 自动读取对应回执。镜像归档采用其他布局时，在对应 `runs` 条目中添加 `completion_receipt`。`report` 与 `completion_receipt` 路径均相对于清单所在目录。

启用该要求后，清单中的每组实验都要提供可校验的完成回执。校验覆盖报告和最佳权重摘要、训练与评测软件、连续且完整的训练轮次，以及同环境资格。原始 Colab 布局中已经存在的回执也会随对应报告一并校验。既有 Kaggle 清单可沿用原有字段。

```powershell
python scripts/aggregate_multiseed.py --manifest path/to/linf_multiseed.yaml --output-dir outputs/multiseed
```
