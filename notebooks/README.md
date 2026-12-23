# Colab 和 Kaggle 运行入口

| 平台 | Notebook | 首次运行 |
| --- | --- | --- |
| Colab | [在 Colab 中打开](https://colab.research.google.com/github/qiuqiuqiuqiuh-ui/adv-robustness-platform/blob/main/notebooks/colab_runner.ipynb) · [源文件](colab_runner.ipynb) | 选用 GPU Runtime，挂载自己的 Google Drive。默认配置用合成数据在 CPU 跑通训练和评测。 |
| Kaggle | [下载或查看 Notebook](kaggle_stage_b_runner.ipynb) | 导入后启用 Internet 以获取公开 GitHub 源码。保持 `RUN_MODE = "preflight"`，先确认源码、环境和配置。 |

两份 Notebook 默认设置 `PRIVATE = False`，可直接获取本公开仓库。使用私有 fork 时才将 `PRIVATE` 设为 `True`，并在平台的 Secrets 中设置只读 `GITHUB_TOKEN`。Kaggle 离线运行时可通过 `PRIVATE_GIT_BUNDLE` 指向已挂载并版本化的 Git bundle。

## 训练和复现

- 设置完整的 40 位 `COMMIT_SHA`、配置路径、`SEED` 与独立的 `EXP_ID`。Kaggle 支持 `train_only`、`eval_only` 和 `train_eval`，并用 `PREVIOUS_OUTPUT_ROOT` 挂载上一个成功版本。复用已有 GPU PyTorch、torchvision 和 CUDA，并记录实际硬件及软件版本。
- 分段训练时保持原配置中的总轮数和学习率调度。Kaggle 使用 `STOP_AFTER_EPOCH` 设置本段终点。Colab 的 `--resume auto` 从 Drive 的 `latest.pt` 恢复，文件不可读时尝试 `latest_prev.pt`。
- 正式评测设置 `MAX_SAMPLES = None`。保留默认 `EVAL_CHECKPOINT` 可按验证指标选择权重，ERM 使用 `best_clean.pt`，PGD-AT 和 TRADES 使用 `best_robust.pt`。评测和续跑时保留相同的 seed、配置和实验标识。
- Kaggle 正式运行设置 `RECORD_PROVENANCE = True`，保留 `/kaggle/working` 下的运行清单、训练日志及评测报告。离线运行时须预先提供对应的源码、CIFAR-10 归档以及评测所需的依赖。Colab 从运行时磁盘读取 CIFAR-10，并将实验产物归档到 Drive。

[Stage B 已发布的训练协议、运行环境和九组结果](../docs/benchmark/stage-b-kaggle/) · [用自己的报告做同环境聚合](../docs/benchmark/stage-b-runtime-lineage.md)
