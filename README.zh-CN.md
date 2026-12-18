# 对抗扰动下的模型鲁棒性研究：中文使用说明

这是按照你的proposal生成的实验项目，使用CIFAR-10、ResNet-18、FGSM、PGD和随机噪声对照。

**代码于2026年12月18日使用AI辅助生成。尚未实际训练模型或运行攻击实验，不能用来证明12月3日之前已完成技术工作。** 你需要理解代码、独立审查实现，并确认导师对核心代码使用AI的规定。详见 [PROVENANCE.md](docs/PROVENANCE.md)。

## 这些文件分别做什么

| 文件 | 作用 |
| --- | --- |
| `data.py` | 下载后读取CIFAR-10，固定训练/验证划分，固定攻击样本 |
| `models.py` | 建立适用于32×32图片的ResNet-18，保存和读取模型 |
| `training.py` | 训练模型，根据验证集保存最佳权重 |
| `attacks.py` | 用FGSM一步修改图片，用PGD反复修改并限制范围 |
| `evaluation.py` | 计算准确率、攻击成功率、运行时间，保存真实输出 |
| `plotting.py` | 根据实际实验结果生成图表 |
| `configs/default.json` | proposal对应的主要实验设置 |
| `configs/pilot.json` | 少量图片、少量迭代的流程试运行设置 |

## 推荐操作顺序

1. 安装Python 3.11或3.12，建立独立虚拟环境。
2. 按 [PyTorch官网](https://pytorch.org/get-started/locally/) 选择与你电脑相符的CPU或CUDA安装命令，然后安装 `requirements.txt`。
3. 下载数据：`python -m adversarial_robustness prepare --download`。
4. 先执行小规模流程：`python -m adversarial_robustness train --config configs/pilot.json`。
5. 用程序实际输出的 `best.pt` 路径进行pilot评估。pilot结果不能当作正式研究结果。
6. 和导师确认训练设置后，使用 `configs/default.json` 训练正式基准模型。
7. 运行 `evaluate`，比较FGSM、PGD与随机噪声。
8. 运行 `sensitivity`，比较PGD参数。
9. 用 `plot` 生成图表，根据实际日志更新logbook和进度报告。

完整命令在 [英文README](README.md) 中。Windows未激活虚拟环境时，可以用 `.\.venv\Scripts\python.exe` 替代命令中的 `python`。

## 默认参数

- 原始50,000张训练图片中，每类取500张作验证集，得到45,000张训练图片和5,000张验证图片。
- 原始10,000张测试图片保持独立；从中固定选每类100张，共1,000张作攻击比较。
- epsilon：0、2/255、4/255、8/255，均针对归一化之前的0到1像素值。
- PGD：20次迭代、步长epsilon/4、5个随机起点。
- 参数研究：epsilon=8/255，迭代10、20、50次，步长epsilon/4与epsilon/8。
- 训练初始建议：100个epoch、SGD、学习率0.1。这些只是可调整的初始配置，不代表已经验证合适或取得某个准确率。

## 运行后会得到什么

程序把实际运行结果放在带真实时间戳的 `runs/` 文件夹：

- 训练日志、最佳模型权重、环境版本和参数；
- 原始图片与攻击图片的预测记录；
- 总体指标、每个类别的记录和扰动范围检查；
- 图表示例和图片对照。

目前没有这些实验结果，也没有预先编好的准确率。下载数据和完整训练需要网络、磁盘空间和计算时间。

Git默认忽略原始数据、模型权重、运行输出和敏感环境文件。GitHub主要保存代码、文档和配置；大型成果另放学校允许的存储位置。
