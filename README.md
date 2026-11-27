# 深度学习模型对抗鲁棒性评测与防御平台

面向 CIFAR-10 图像分类的可复现实验平台。阶段 1 提供 CIFAR ResNet-18、原始像素 DataLoader、训练和评测接口、Checkpoint 与 CI。CPU 烟雾流程使用合成图像验证参数更新、模型保存与重载、JSON 指标和日志。

```mermaid
flowchart LR
    D["CIFAR-10 · [0, 1]"] --> M["NormalizedModel → ResNet-18"]
    M --> T["Train / Val"]
    T --> C["Checkpoint"]
    C --> E["Test / Evaluation"]
    E --> R["JSON / JSONL"]
```

## 本地验证

在仓库根目录使用 PowerShell 7。已有项目虚拟环境时直接使用其解释器。

```powershell
python -m venv ".venv"
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython -m pip install --index-url "https://download.pytorch.org/whl/cpu" "torch==2.6.0" "torchvision==0.21.0"
& $projectPython -m pip install -r "requirements.txt" -e .
& $projectPython -m ruff check .
& $projectPython -m pytest -v
& $projectPython "scripts/train.py" --config "configs/smoke_cpu.yaml"
& $projectPython "scripts/evaluate.py" --config "configs/smoke_cpu.yaml"
```

烟雾评测使用独立的合成样本，默认在 `outputs/` 写入模型、日志与报告。Colab 运行时使用 `python -m pip install -r requirements-colab.txt` 和 `python -m pip install -e . --no-deps`，复用运行时提供的 PyTorch。

## 公共接口

| 对象 | 约定 |
| --- | --- |
| `data/cifar10.py` | `build_cifar10_loaders` 返回 `train`、`val`、`test`。图像为 float32 `[B, 3, 32, 32]` 且位于 `[0, 1]`，标签为 int64 `[B]`。训练集 50k 内确定性分为 45k/5k，专用的 10k 测试集用于最终评测。 |
| `models/` | `NormalizedModel(backbone, mean, std)` 在模型内部按通道归一化。默认构建名为 `resnet18_cifar`，logits 为 `[B, num_classes]`。 |
| `attacks/base.py` | `BaseAttack.generate(model, x, y)` 及 `__call__` 按相同契约返回浮点、已 detach 的 `[0, 1]` 图像。子类通过 `attack_context(model)` 使用输入梯度，并恢复子模块模式与参数梯度属性。 |
| `defenses/base.py` | `BaseDefense(model, train_loader, val_loader, optimizer, scheduler, config)`。每次 `train_epoch(epoch)` 返回 `train_loss`、`train_acc`、`val_clean_acc`、`val_robust_acc`。epoch 从 0 起算，缺少鲁棒评测时该值为 `None`。 |
| `evaluation/schema.py` | `EvaluationReport` 记录 clean / robust accuracy、epsilon 曲线、自检、样本数、Checkpoint 路径与实验元数据。准确率统一使用 `[0, 1]`。 |
| `utils/checkpoint.py` | Checkpoint 保存已完成的 epoch、模型/优化器/调度器状态、可选 scaler、验证集最佳鲁棒准确率、随机状态与元数据。基础 I/O 使用同目录临时文件与原子替换，文件读取使用 weights-only 模式。 |
| `scripts/` | 两个 CLI 共享 `--config`、`--data-dir`、`--checkpoint-dir`、`--log-dir`、`--report-dir`、`--resume`、`--device`、`--seed`。CLI 覆盖 YAML，路径相对于命令的工作目录。烟雾评测默认加载 `latest.pt`，也可用 `--resume` 指定文件。 |

## 目录

- `src/adv_platform/` 维护模型、数据、训练与评测契约及工具。
- `configs/` 提供 CPU 烟雾配置和三组 CIFAR-10 实验配置。
- `scripts/` 提供两个命令入口，`notebooks/` 留给 Colab 调度。
- `tests/` 包含无需下载 CIFAR-10 的 CPU 测试。

## CIFAR-10 基准结果

以下位置留待真实测试集评测。采用 `ε = 8/255` 的 L∞ 像素空间预算。

| 方法 | Clean | FGSM | PGD-20 | AutoAttack |
| --- | ---: | ---: | ---: | ---: |
| Standard ERM | 待测 | 待测 | 待测 | 待测 |
| PGD-AT | 待测 | 待测 | 待测 | 待测 |
| TRADES | 待测 | 待测 | 待测 | 待测 |
