# adv-robustness-platform 开发与审查规范

## 科研约束

- DataLoader 输出为 [0, 1] 的浮点像素张量。由 NormalizedModel 在前向归一化，扰动的范数与边界使用像素空间。
- CIFAR-10 ResNet-18 使用 3×3、stride 1、padding 1、无偏置的 `conv1`，以及 `nn.Identity()` 形式的 `maxpool`。
- 对抗样本生成期间保持 eval 模式和参数梯度隔离。结束时恢复各子模块模式与参数的 requires_grad 状态，保留调用者已有梯度。
- CIFAR-10 训练集默认按 45k/5k 确定性分为训练和验证，增强仅用于训练。鲁棒选模使用验证集，官方测试集保留给最终评测。

## 工程约束

- 使用 Python 3.10+、`src/adv_platform` 与可编辑安装。核心接口提供类型标注及张量的形状和 dtype 说明。
- Colab 复用已安装的 PyTorch、torchvision 和 CUDA。路径由 YAML 或 CLI 传入，数据经本地磁盘读取。
- 阶段 1 的接口契约见 README。涉及兼容性变更须经用户授权，并在 PR 描述中注明 `BREAKING CONTRACT`。
- 功能改动在独立 Worktree 中完成。推送前运行 `ruff check .` 与 `pytest`，PR 经 CI 与 Antigravity 独立只读复审后合入 `main`。
