# CIFAR-10 评测

完整命令使用包含 2A 攻击工厂的 Git revision。ERM 默认从 `--checkpoint-dir` 载入 `best_clean.pt`，对抗训练默认载入 `best_robust.pt`。`--resume auto` 优先载入 `latest.pt`，并在其不可读时尝试 `latest_prev.pt`。`--resume` 也接受显式权重路径。`--max-samples` 截取官方测试集的固定前缀，清洁和扰动指标使用相同样本。

```powershell
python "scripts/evaluate.py" --config "configs/cifar10_erm.yaml" --checkpoint-dir "outputs/checkpoints" --max-samples 1000
```

报告保存 JSON、CSV、Markdown、300 DPI 退化曲线及样本图。鲁棒准确率要求同一张图的原始和扰动预测都正确，JSON 同时保留仅按扰动预测计算的准确率。ECE 使用等宽置信度分箱。梯度掩蔽检查是实验诊断，结果不提供鲁棒性认证。

默认运行 FGSM、PGD-20、epsilon 扫描和大预算诊断。Sweep 若使用基准预算的五位小数表示，则复用基准 PGD-20 并在报告记录实际预算。零预算始终独立于非零预算。安装可选的 AutoAttack 后，可在 YAML 下启用 `evaluation.autoattack: true`。安装方式与版本说明见 [AutoAttack 官方项目](https://github.com/fra31/auto-attack)。

## 阶段 B 消融与双范数协议

- Kaggle 的 ERM L2 评测沿用原训练 `CONFIG`、`EXP_ID`、seed 和提交。设置 `RUN_MODE="eval_only"`、`EVAL_NORM="L2"`，并挂载完成全部轮次的 ERM 输出版本。入口核对原清单和 checkpoint，读取 `best_clean.pt`，在 `reports/<EXP_ID>-l2/` 保存报告，评测预算为像素空间 L2 `0.5`。
- 汇总命令为 `python scripts/aggregate_ablations.py --kind ema --manifest FILE --output-dir DIR`，L2 使用 `--kind l2`。清单包含 `schema_version: 1`、`kind`、`required_seed` 和 `runs`。每行填写 `method`、`seed` 和相对 `report` 路径，EMA 每行还需填写布尔值 `ema`，L2 清单需用 `erm_linf_report` 指向用于复核同一权重的 L∞ 报告。默认验收每份报告的 10,000 张官方测试图像。
