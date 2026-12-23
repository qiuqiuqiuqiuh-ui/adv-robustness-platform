# 汇总自己的 Stage B 实验

用 [aggregate_multiseed.py](../../scripts/aggregate_multiseed.py) 生成逐 seed 表、均值与样本标准差、同 seed 配对差和 PGD-20 曲线。准备同一协议下的 ERM、PGD-AT、TRADES 报告，每个方法至少两个共同 seed。

## 准备清单

将下面的模板保存为 `cohort.yaml`，替换成自己的报告和回执路径。路径相对于清单文件。为每个方法和 seed 保留对应的 `eval_report.json` 及完成回执。

```yaml
schema_version: 1
kind: multiseed
require_runtime_lineage: true
required_methods: [erm, pgd_at, trades]
required_seeds: [42, 43]
runs:
  - {method: erm, seed: 42, report: runs/erm-s42/eval_report.json, completion_receipt: runs/erm-s42/evaluation-complete.json}
  - {method: erm, seed: 43, report: runs/erm-s43/eval_report.json, completion_receipt: runs/erm-s43/evaluation-complete.json}
  - {method: pgd_at, seed: 42, report: runs/pgd-at-s42/eval_report.json, completion_receipt: runs/pgd-at-s42/evaluation-complete.json}
  - {method: pgd_at, seed: 43, report: runs/pgd-at-s43/eval_report.json, completion_receipt: runs/pgd-at-s43/evaluation-complete.json}
  - {method: trades, seed: 42, report: runs/trades-s42/eval_report.json, completion_receipt: runs/trades-s42/evaluation-complete.json}
  - {method: trades, seed: 43, report: runs/trades-s43/eval_report.json, completion_receipt: runs/trades-s43/evaluation-complete.json}
```

原始 Colab 布局为 `<实验>/evaluation-<ID>/reports/eval_report.json` 时，脚本可以自动定位 `<实验>/evaluation-complete.json`。对于其他布局，显式填写 `completion_receipt`。回执记录各训练分段的 GPU 和软件环境、评测环境，以及最佳权重和报告的 SHA-256。发布的 Kaggle 同环境九组回执由原始训练与评测清单核验后在本地生成。

```bash
python scripts/aggregate_multiseed.py --manifest cohort.yaml --output-dir outputs/multiseed
```

默认验收每份报告包含 CIFAR-10 官方测试集的 10,000 张图像。脚本核对共同 seed、模型及评测协议、报告与权重摘要、运行环境以及训练轮次是否连续完整。在缺少谱系回执时，省略 `require_runtime_lineage` 可按报告级字段汇总，结果的环境说明应以实际已有证据为准。

## 比较时记录什么

- **权重怎么选。** 用验证集选 checkpoint，留官方测试集做最终比较。保存选模指标、轮次和权重身份。
- **测的是同一件事。** 固定测试范围、扰动范数与预算、攻击实现和源码提交。样本子集适合流程验证，完整测试集才和已发布的 10k 表同口径。
- **重复是否配对。** 让各方法共享同一组 seed，再逐 seed 计算差值。记录每段 GPU 和软件版本，尤其是中途换卡时。报告均值和样本标准差，并注明独立训练重复数。
- **准确率和置信度的分母。** 正式鲁棒准确率要求干净图和扰动图均预测正确。ECE 使用对应输入下的 top-1 正确率。两列都可用于分析，复算时须保留各自的定义。

[公开的九组示例及来源记录](stage-b-kaggle/)
