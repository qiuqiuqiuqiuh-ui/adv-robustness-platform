# Colab

在 Colab 打开 `colab_runner.ipynb`，选用 GPU Runtime，然后按单元格顺序执行。测试此 PR 时，将 `BRANCH` 设为 `feat/colab-integration`。正式实验使用已包含训练和评测实现的分支或精确提交；配置、实验目录身份和计算设备可在笔记本中设定。

私有仓库使用只读的 Colab Secret `GITHUB_TOKEN`。笔记本通过仅在 Git fetch 进程中生效的请求头提供凭据。CIFAR-10 从 Colab 本地磁盘读取，Drive 保存校验过的归档和实验产物。

`--resume auto` 优先读取 `latest.pt`，不可读时回退到 `latest_prev.pt`。使用不同实验配置时使用独立的 `EXP_ID`。提供验证鲁棒准确率时保存 `best_robust.pt`，提供验证干净准确率时可独立保存 `best_clean.pt`。当某个最佳文件缺失或不可读时，下一个带对应验证分数的 epoch 会补建它。

`MAX_SAMPLES` 控制完整评测的样本上限。`EVAL_CHECKPOINT` 可覆盖权重路径，也可设为 `auto` 从最新的可读权重评测。留空时，完整评测使用所选仓库版本的默认选模规则，smoke 使用 `auto`。
