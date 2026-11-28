# CIFAR-10 评测

完整命令使用包含 2A 攻击工厂的 Git revision。ERM 默认从 `--checkpoint-dir` 载入 `best_clean.pt`，对抗训练默认载入 `best_robust.pt`。`--resume auto` 优先载入 `latest.pt`，并在其不可读时尝试 `latest_prev.pt`。`--resume` 也接受显式权重路径。`--max-samples` 截取官方测试集的固定前缀，清洁和扰动指标使用相同样本。

```powershell
python "scripts/evaluate.py" --config "configs/cifar10_erm.yaml" --checkpoint-dir "outputs/checkpoints" --max-samples 1000
```

报告保存 JSON、CSV、Markdown、300 DPI 退化曲线及样本图。鲁棒准确率要求同一张图的原始和扰动预测都正确，JSON 同时保留仅按扰动预测计算的准确率。ECE 使用等宽置信度分箱。梯度掩蔽检查是实验诊断，结果不提供鲁棒性认证。

默认运行 FGSM、PGD-20、epsilon 扫描和大预算诊断。Sweep 若使用基准预算的五位小数表示，则复用基准 PGD-20 并在报告记录实际预算。零预算始终独立于非零预算。安装可选的 AutoAttack 后，可在 YAML 下启用 `evaluation.autoattack: true`。安装方式与版本说明见 [AutoAttack 官方项目](https://github.com/fra31/auto-attack)。
