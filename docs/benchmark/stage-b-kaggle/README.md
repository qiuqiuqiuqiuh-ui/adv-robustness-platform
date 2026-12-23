# Stage B CIFAR-10 L∞ 多种子基准

三种训练方法各使用 seed 42、43、44，共九组独立训练。每组训练 100 轮，在验证集选取权重后，用 CIFAR-10 官方测试集的 10,000 张图像统一评测。ERM 按验证集 Clean accuracy 选模，PGD-AT 和 TRADES 按验证集 PGD-10 accuracy 选模。

九组训练与评测使用 Kaggle Tesla T4、PyTorch 2.11.0+cu130、torchvision 0.26.0+cu130、CUDA 13.0，训练和评测源码提交为 [`9e14b6bd8482`](https://github.com/qiuqiuqiuqiuh-ui/adv-robustness-platform/commit/9e14b6bd8482940d941a2a2aca7d6b2f1cc9b920)。聚合按[运行谱系规范](../stage-b-runtime-lineage.md)开启 `require_runtime_lineage`，对照原始清单检查训练分段、最佳权重和评测报告的 SHA-256。

| 方法 | Clean | FGSM | PGD-20 | AutoAttack |
| --- | ---: | ---: | ---: | ---: |
| ERM | 94.61 ± 0.23 | 37.91 ± 1.19 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| PGD-AT | 81.33 ± 1.15 | 54.09 ± 1.04 | 47.29 ± 0.26 | 43.80 ± 0.56 |
| TRADES | 81.66 ± 0.68 | 57.38 ± 0.39 | 51.30 ± 0.41 | 48.21 ± 0.48 |

准确率以百分数表示，表中为三组训练的均值 ± 样本标准差。对抗评测使用像素空间中的 L∞ ε = 8/255。按 seed 配对后，TRADES 相对 PGD-AT 的 PGD-20 和 AutoAttack 准确率分别高 4.01 ± 0.61 和 4.41 ± 1.03 个百分点。三个 seed 的配对结果用于描述性比较。

![九组实验的 PGD-20 扰动预算曲线](multiseed_robustness_curves.png)

- [逐 seed、汇总及配对表](multiseed_table.md) · [机器可读 CSV](multiseed_table.csv)
- [逐 seed PGD-20 曲线点](pgd20-curves.csv)覆盖 0、2、4、8、12、16 / 255 六个预算。
- [逐 seed 校准指标](calibration-per-run.csv)使用 15 个置信度分箱。以 `confidence − accuracy` 计算有符号校准差，其中 `accuracy` 来自校准探针，`formal_accuracy` 来自正式评测。两列在 36 条观测中的 6 条上有差异。

CSV 中的准确率、置信度、校准误差和配对差值均以比例存储。曲线点与校准指标保留源评测报告的 SHA-256，公开表省略本地归档路径。

[逐运行来源记录](run-provenance.json)提供实际训练分段的末轮、选中 checkpoint 的轮次与验证指标、checkpoint 和原始报告的 SHA-256。轮次从 1 开始，验证准确率以比例记录。该 JSON 是从已验收清单提取的公开摘要。读者可用公开 CSV 复算逐种子汇总与配对差，复跑完整训练和评测需要自备 CIFAR-10 与计算环境。
