# Colab

在 Colab 打开 `colab_runner.ipynb`，选用 GPU Runtime，然后按单元格顺序执行。测试此 PR 时，将 `BRANCH` 设为 `feat/colab-integration`。正式实验使用已包含训练和评测实现的分支或精确提交；配置、实验目录身份和计算设备可在笔记本中设定。

私有仓库使用只读的 Colab Secret `GITHUB_TOKEN`。笔记本通过仅在 Git fetch 进程中生效的请求头提供凭据。CIFAR-10 从 Colab 本地磁盘读取，Drive 保存校验过的归档和实验产物。

`--resume auto` 优先读取 `latest.pt`，不可读时回退到 `latest_prev.pt`。使用不同实验配置时使用独立的 `EXP_ID`。最佳模型按验证集鲁棒准确率保留为 `best_robust.pt`。
