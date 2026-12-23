# 深度学习模型对抗鲁棒性评测与防御平台

本项目提供 CIFAR-10 图像分类模型的训练、对抗鲁棒性评测及结果汇总工具。可以在 CPU 上跑通流程，在 GPU 上比较 ERM、PGD-AT 与 TRADES，也可以用自己的实验报告做多种子配对比较。

Train and evaluate CIFAR-10 classifiers with ERM, PGD-AT and TRADES, compare matched seeds, and audit evaluation reports. For a first run, see [CPU quickstart](#cpu-快速开始) or the [Colab and Kaggle notebooks](notebooks/README.md).

- **看结果** · [Stage B Kaggle T4 同环境基准](docs/benchmark/stage-b-kaggle/)包含九组训练、10,000 张官方测试图像的逐种子结果、配对统计、扰动预算曲线和校准指标。
- **跑流程** · [CPU 快速开始](#cpu-快速开始)使用合成样本，无需下载 CIFAR-10 或获取训练权重。
- **做比较** · [同环境聚合指南](docs/benchmark/stage-b-runtime-lineage.md)说明如何组织自己的运行记录、审计权重与报告并生成配对表。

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

## CPU 快速开始

要求 Python 3.10+。克隆公开仓库后，在仓库根目录执行。下面固定 CPU 版 PyTorch 2.6.0 与 torchvision 0.21.0，与 CI 的测试依赖一致。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
```

Windows PowerShell 7 可用 `..venvScriptsActivate.ps1` 激活环境，也可直接用 `..venvScriptspython.exe` 替换下列命令中的 `python`。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0" "torchvision==0.21.0"
python -m pip install -r requirements.txt -e .
python scripts/train.py --config configs/smoke_cpu.yaml
python scripts/evaluate.py --config configs/smoke_cpu.yaml
```

模型、日志和评测报告默认写入 `outputs/`。合成样本用于验证训练、保存权重和读取报告的流程。运行 `python -m ruff check .` 和 `python -m pytest` 可核验本地安装。

## 可复用工具

| 任务 | 入口 |
| --- | --- |
| 训练并从上次完成的轮次续跑 | [train.py](scripts/train.py) · [实验配置](configs/) |
| 对自己的 CIFAR-10 权重做评测、输出诊断并按 batch 续评 | [evaluate.py](scripts/evaluate.py) · [评测说明](src/adv_platform/evaluation/README.md) |
| 评测 RobustBench 权重或测量模型之间的迁移表现 | [evaluate_external.py](scripts/evaluate_external.py) · [evaluate_transfer.py](scripts/evaluate_transfer.py) · [对应配置](configs/stage_b/) |
| 聚合逐种子结果、计算配对差异或评估 EMA、L2 消融 | [aggregate_multiseed.py](scripts/aggregate_multiseed.py) · [清单示例](docs/benchmark/stage-b-runtime-lineage.md) · [消融用法](src/adv_platform/evaluation/README.md#阶段-b-消融与双范数协议) |
| 缓存逐样本 logits、标签和预测结果，开展校准分析 | [extract_calibration_cache.py](scripts/extract_calibration_cache.py) · [缓存用法](#cifar-10-校准缓存) |

从仓库根目录运行相应脚本并加 `--help` 查看参数。使用启用了 AutoAttack 的配置前，执行 `python -m pip install -r requirements-autoattack.txt`。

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

## GPU 训练和评测

打开 [Colab 或 Kaggle 的运行说明](notebooks/README.md)，选择 GPU 运行时并使用平台自带的 PyTorch、torchvision 和 CUDA。公开仓库的 Notebook 默认匿名获取源码。以下三种配置都使用 CIFAR-10 ResNet-18。对比时固定 `COMMIT_SHA`，用不同的 `EXP_ID` 保存各方法及 seed 的结果。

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

同一 seed 的三个方法均评测完成后，可把包含各方法报告的目录传给汇总 CLI。以下命令从仓库根目录执行。Colab 的 Drive 路径为 `/content/drive/MyDrive/adv-robustness-exp/reports`。多个 seed 的结果可用 [Stage B 清单](docs/benchmark/stage-b-runtime-lineage.md)聚合。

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
- `configs/` 提供 CPU 烟雾配置、CIFAR-10 基线以及 Stage B 的 EMA、L2、TRADES β、RobustBench 和迁移评测配置。
- `scripts/` 提供训练、评测、校准缓存、迁移评测和基准汇总命令。
- `notebooks/` 提供 Colab 和 Kaggle 运行入口。
- `tests/` 包含无需下载 CIFAR-10 的 CPU 测试。
- `docs/benchmark/` 保存正式基准的汇总表和 PGD-20 曲线。

## CIFAR-10 基准结果

### Stage B · Kaggle T4 同环境九组

ERM、PGD-AT 和 TRADES 分别使用 seed 42、43、44。训练与评测均使用 Tesla T4、PyTorch `2.11.0+cu130`、torchvision `0.26.0+cu130`、CUDA 13.0，源码提交为 `9e14b6bd8482`。每组在验证集选模后，统一在 CIFAR-10 官方测试集的 10,000 张图像上评测。

在 L∞ ε = 8/255 下，TRADES 的 AutoAttack 平均准确率为 48.21%，PGD-AT 为 43.80%。按 seed 配对计算，TRADES 高出 4.41 ± 1.03 个百分点（均值 ± 样本标准差，三对）。复用这个协议时，应记录每个分段的实际环境，并在同 seed、同测试口径下比较。

[九组基准、配对表和曲线](docs/benchmark/stage-b-kaggle/) · [逐运行来源记录](docs/benchmark/stage-b-kaggle/run-provenance.json)

### 历史基准 · Colab 单 seed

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

Google Drive 报告目录依次为 `reports/cifar10_erm`、`reports/cifar10_pgd_at` 和 `reports/cifar10_trades`。三份评测报告记录 PyTorch `2.14.1+cu130`、CUDA 13.0 和 AutoAttack 固定提交 `a39220048b3c9f2cca9a4d3a54604793c68eca7e`。ERM 在 Tesla T4 训练和评测。PGD-AT 在 Tesla T4 完成第 1–24 轮，在 NVIDIA A100-SXM4-80GB 完成第 25–100 轮及评测。TRADES 在 NVIDIA A100-SXM4-80GB 训练和评测。

[汇总表 Markdown](docs/benchmark/comparison_table.md) · [汇总表 CSV](docs/benchmark/comparison_table.csv)

[训练动态、校准与对抗样例](docs/benchmark/analysis.md)
