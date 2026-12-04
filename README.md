# CIFAR-10 图像分类实验

本实验比较数据增强和 SE 通道注意力对自建卷积网络的影响，并在 MobileNetV3-Small 上分别评估 ImageNet 预训练、裁剪与翻转、标签平滑和早停。自建 CNN 的最佳配置为**随机裁剪与水平翻转加 SE**，官方测试集 Top-1 准确率为 **89.73%（8,973 / 10,000）**。

## 数据与评估

从 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 官方训练集按类别分层抽取 5,000 张验证图，其余 45,000 张用于训练，随机种子为 42。数据增强只在训练阶段使用。主实验按最高验证准确率选择模型和轮次，同分时选择验证交叉熵较低的权重。官方测试集用于主实验最终评估，MobileNetV3-Small 拓展实验在相同验证划分上比较。

| 主实验              | 最佳轮次 | 验证准确率 |
| ------------------- | -------: | ---------: |
| 自建 CNN            |       24 |     88.08% |
| CNN + 数据增强      |       23 |     90.32% |
| CNN + 数据增强 + SE |       23 |     91.00% |

MobileNetV3-Small 的四组结果为随机初始化 **73.26%**、预训练并裁剪翻转 **88.04%**、预训练并仅翻转 **87.18%**、预训练并加入标签平滑 **88.02%**。附加试跑设置 16 轮上限，第 9 轮触发早停，保留第 7 轮权重（85.92%）。

## 运行环境

记录使用 Python 3.12.14、PyTorch 2.11.0、torchvision 0.26.0 和 RTX 4060 Laptop GPU，训练启用 FP16 自动混合精度。以下为 Windows PowerShell 命令，在项目根目录执行。

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
```

使用 CPU 时可将 PyTorch 索引改为 `https://download.pytorch.org/whl/cpu`，训练脚本可加 `--device cpu`。首次运行时 torchvision 会下载 CIFAR-10，首次微调会下载 ImageNet 初始权重。已有数据可用 `--data <目录>` 指定。不同设备和库版本可能产生浮点差异。

## 复现

重新训练三组 CNN、评估最佳模型，并运行拓展对照和早停试跑：

```powershell
& $python run_experiment.py all --output results_reproduced/cnn
& $python run_extension.py --output results_reproduced/mobilenet
& $python run_extension.py --runs pretrained_crop_flip_ce --epochs 16 --output results_reproduced/early_stop
```

用随附权重单独复核官方测试结果：

```powershell
New-Item -ItemType Directory -Force results_reproduced/evaluation | Out-Null
Copy-Item -Path results/attention.pt,results/validation.json -Destination results_reproduced/evaluation
& $python run_experiment.py evaluate --output results_reproduced/evaluation
```

从随附记录重新生成训练曲线、测试条形图和三张错分样本的 Grad-CAM：

```powershell
& $python plot_results.py --results results --output figures_reproduced --examples 7168 9819 1126
```

图形需要中文字体时可用 `--font <字体文件>` 指定。样本编号从官方测试集的 0 号开始，Grad-CAM 在最后一层卷积上针对预测类别计算。

## 文件结构

| 路径                                              | 内容                                                         |
| ------------------------------------------------- | ------------------------------------------------------------ |
| `run_experiment.py`                               | 自建 CNN、训练、验证和测试评估                               |
| `run_extension.py`                                | MobileNetV3-Small 对照和早停实验                             |
| `plot_results.py`                                 | 从指标、错分记录和权重生成图表                               |
| `results/`                                        | 主实验逐轮指标、验证与测试汇总、混淆矩阵、错分记录及最终测试权重 |
| `results/extension/`、`results/early_stop_trial/` | 拓展对照和早停试跑的参数、摘要与逐轮指标                     |
| report                                            | 实验报告                                                     |
