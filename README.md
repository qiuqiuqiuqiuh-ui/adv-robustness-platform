# 深度学习模型对抗鲁棒性评测与防御平台

本项目评测 CIFAR-10 图像分类模型在原始像素扰动下的表现。支持 Standard ERM、PGD-AT、TRADES，提供 FGSM、PGD-20 和 AutoAttack 基准、断点续训、实验报告和跨模型汇总。

```mermaid
flowchart LR
    D["CIFAR-10 · [0, 1]"] --> M["NormalizedModel → ResNet-18"]
    M --> T["Train / Val"]
    T --> C["Checkpoint · latest / best"]
    C -->|Resume| T
    C --> E["Test / Evaluation"]
    E --> R["各模型报告"]
    R --> A["比较表与退化曲线"]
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
| `scripts/` | `train.py` 与 `evaluate.py` 共享 `--config`、`--data-dir`、`--checkpoint-dir`、`--log-dir`、`--report-dir`、`--resume`、`--device`、`--seed`。CLI 覆盖 YAML，路径相对于命令的工作目录。烟雾评测默认加载 `latest.pt`，也可用 `--resume` 指定文件。 |

## Colab 正式基准

在 Colab 打开 [colab_runner.ipynb](notebooks/colab_runner.ipynb)，选择 GPU，并授予该 Notebook 读取只读的 `GITHUB_TOKEN`。三次运行使用同一个 `COMMIT_SHA` 和各自的 `EXP_ID`。依次完成 ERM、PGD-AT 和 TRADES。

| 方法 | `CONFIG` | `EXP_ID` | 最终评测权重 |
| --- | --- | --- | --- |
| Standard ERM | `configs/cifar10_erm.yaml` | `cifar10_erm` | `best_clean.pt` |
| PGD-AT | `configs/cifar10_pgd_at.yaml` | `cifar10_pgd_at` | `best_robust.pt` |
| TRADES | `configs/cifar10_trades.yaml` | `cifar10_trades` | `best_robust.pt` |

三个配置使用 100 epochs、batch size 128、SGD（学习率 0.1，momentum 0.9，weight decay 5e-4）和 cosine 调度。对抗训练使用像素空间 L∞ 预算 `8/255`、步长 `2/255`、10 步，TRADES 使用 `beta = 6.0`。Colab 安装固定提交的 AutoAttack 并复用运行时 PyTorch 和 CUDA。

从上到下执行 Notebook。训练通过 `--resume auto` 在同一个 `EXP_ID` 下续训。评测时保留 `EVAL_CHECKPOINT = ""` 以按方法选模。可先用 `MAX_SAMPLES = 1000` 检查评测链路，正式表格使用 `MAX_SAMPLES = None` 的完整 10,000 张测试图像。

需要分段完成正式评测时，可给 `scripts/evaluate.py` 追加
`--evaluation-state /path/on/drive/evaluation.pt --max-batches 4`。
每个完整 batch 的全部攻击完成后，程序将累计正确数、损失、ECE 分箱和示例原子保存；
到达本次 batch 上限后正常暂停，不生成部分正式报告。再次执行同一命令会恢复进度，
直到覆盖完整测试范围才输出报告。省略 `--max-batches` 可持续运行并保留逐 batch 断点。
断点绑定权重哈希、源码提交、协议、数据范围、batch 大小、seed 和 GPU/软件环境；
不兼容环境或损坏断点会报错。使用固定顺序、无随机增强的测试集，保留同一断点路径，
不要同时启动多个写入该路径的评测。Colab 的断点路径须位于已挂载的 Google Drive。

三份报告齐备后，将 Drive 的 `reports/` 目录路径传给汇总 CLI。以下命令从仓库根目录执行。Colab 的 Drive 路径为 `/content/drive/MyDrive/adv-robustness-exp/reports`。

```powershell
python "scripts/aggregate_results.py" --reports-dir "reports" --output-dir "outputs/cifar10-benchmark" --expected-samples 10000
```

汇总脚本核对样本数、提交、随机种子、攻击预算和 epsilon 网格，生成 `comparison_table.md`、`comparison_table.csv` 和 300 DPI 的 `robustness_curves.png`。发布结果时将表格和图与对应提交及三个实验目录一起记录。

## CIFAR-10 校准缓存

`scripts/extract_calibration_cache.py` 从已有权重提取 logits、标签、样本索引和局部概率变化。验证域对应 CIFAR-10 训练集内按训练 seed 划出的 5,000 张验证图像。测试域默认覆盖官方 10,000 张图像。`--group base` 提取基础域，`--group strong` 提取 AutoAttack 域，`--group all` 提取两者。运行 AutoAttack 域前按 `requirements-autoattack.txt` 安装固定版本。

准备 JSON 清单，顶层为 `schema_version: 1` 与 `models`。在 `models` 下为每个模型指定 ID，并提供 `weight`（清单目录下的相对路径）、`checkpoint_sha256`、完整 `training_commit`、整数 `training_seed`、`norm`（`Linf` 或 `L2`）和 `model_config`（训练 YAML 中的 `model`）。可选 `transfer_proxy` 为清单中的另一个模型 ID，指定后会额外提取迁移评测域。

```bash
python scripts/extract_calibration_cache.py --model-manifest models.json --data ./data --output outputs/calibration --group all
```

每个模型及评测域生成 `values.pt` 和 `manifest.json`。重跑时脚本核对协议与文件哈希后复用已有缓存。

## 科研与复现约束

- 训练和评测都接收 `[0, 1]` 像素。归一化在模型内部执行，扰动预算在像素空间定义。
- 训练集和验证集来自 CIFAR-10 训练划分。根据验证数据选模，官方测试集只用于最终评测。
- 评测覆盖扰动合规和梯度掩蔽诊断。鲁棒准确率要求原图及扰动图均分类正确。报告记录已使用的样本数、参数、提交与设备。
- 每轮持久化原子 checkpoint，保留最新可读历史备份。恢复模型、优化器、调度器、AMP scaler 和随机状态后从上次完成的 epoch 继续。

## 目录

- `src/adv_platform/` 维护模型、数据、训练与评测契约及工具。
- `configs/` 提供 CPU 烟雾配置和三组 CIFAR-10 实验配置。
- `scripts/` 提供三个 CLI 入口：`train.py`、`evaluate.py`、`aggregate_results.py`。
- `notebooks/` 提供 Colab 运行入口。
- `tests/` 包含无需下载 CIFAR-10 的 CPU 测试。
- `docs/benchmark/` 保存正式基准的汇总表和 PGD-20 曲线。

## CIFAR-10 基准结果

三组 CIFAR-10 ResNet-18 实验均使用官方测试集的 10,000 张图像，固定提交 `fe4c18d613d173e8eb71de5657168249ce5182ca` 和 seed 42。表中的三种攻击采用像素空间 L∞ 预算 `ε = 8/255`。

| 方法 | Clean | FGSM | PGD-20 | AutoAttack |
| --- | ---: | ---: | ---: | ---: |
| Standard ERM | 94.75% | 39.23% | 0.00% | 0.00% |
| PGD-AT | 80.41% | 53.97% | 48.37% | 44.67% |
| TRADES | 82.24% | 57.32% | 50.92% | 47.72% |

在本次单 seed 实验中，TRADES 的 AutoAttack 准确率比 PGD-AT 高 3.05 个百分点，Clean 准确率低于 Standard ERM 12.51 个百分点。

![三种训练方法在不同扰动预算下的 PGD-20 鲁棒准确率](docs/benchmark/robustness_curves.png)

曲线的 PGD-20 扰动预算为 `{0, 2, 4, 8, 12, 16}/255`。三份正式报告的四项诊断均通过，覆盖退化曲线单调性、PGD-20 与 FGSM 的准确率顺序、大预算 `ε = 0.5` 下鲁棒准确率归零，以及扰动界合规。

训练均完成 100 轮。按从 1 开始的轮次计数，ERM 用第 99 轮的 `best_clean.pt`（验证集 Clean 准确率 94.90%），PGD-AT 和 TRADES 分别用第 66、92 轮的 `best_robust.pt`（验证集 PGD-10 鲁棒准确率 50.38%、53.06%）。

Google Drive 报告目录依次为 `reports/cifar10_erm`、`reports/cifar10_pgd_at` 和 `reports/cifar10_trades`。实测使用 PyTorch `2.14.1+cu130`、CUDA 13.0 和 AutoAttack 固定提交 `a39220048b3c9f2cca9a4d3a54604793c68eca7e`。ERM 在 T4 上完成训练和评测。PGD-AT 在 T4 上完成前 24 轮，在 A100 上续训和评测。TRADES 在 A100 上完成训练和评测。

[汇总表 Markdown](docs/benchmark/comparison_table.md) · [汇总表 CSV](docs/benchmark/comparison_table.csv)

[训练动态、校准与对抗样例](docs/benchmark/analysis.md)

[Stage B Kaggle T4 同环境九组基准](docs/benchmark/stage-b-kaggle/)
