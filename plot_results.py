"""从保存的实验结果绘制训练曲线、测试概况和 Grad-CAM。"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from matplotlib import font_manager
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

from run_experiment import RUNS, ImageBatches, SmallCNN

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUN_LABELS = {"plain": "普通 CNN", "augmented": "数据增强", "attention": "数据增强 + SE"}
CLASS_LABELS = dict(zip(
    ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"),
    ("飞机", "小汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"),
))
COLORS = ("#52677e", "#b45129", "#007473")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def configure_font(path):
    if path:
        font_manager.fontManager.addfont(str(path))
        family = font_manager.FontProperties(fname=path).get_name()
    else:
        available = {font.name for font in font_manager.fontManager.ttflist}
        family = next(
            (name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
             if name in available),
            None,
        )
        if not family:
            raise SystemExit("请用 --font 指定支持中文的字体文件，例如 msyh.ttc。")
    plt.rcParams.update({
        "font.family": family, "font.size": 10, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa8b4",
        "text.color": "#172535", "axes.labelcolor": "#263746",
        "xtick.color": "#39495a", "ytick.color": "#39495a",
    })


def plot_curves(results, output, metrics, validation):
    histories = {name: read_csv(results / f"{name}_history.csv") for name in validation}
    winner = metrics["model"]
    best_epoch = metrics["epoch"]
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 5.0), layout="constrained")
    for column, (metric, unit, scale) in enumerate((("loss", "交叉熵损失", 1), ("accuracy", "准确率（%）", 100))):
        top, bottom = axes[:, column]
        history = histories[winner]
        for key, label, color, style in (
            ("train", "训练集", COLORS[0], "--"), ("val", "验证集", COLORS[2], "-")
        ):
            top.plot(
                [int(row["epoch"]) for row in history],
                [float(row[f"{key}_{metric}"]) * scale for row in history],
                label=label, color=color, linestyle=style, linewidth=1.8,
            )
        best = next(row for row in history if int(row["epoch"]) == best_epoch)
        top.scatter(best_epoch, float(best[f"val_{metric}"]) * scale, color=COLORS[2], s=27, zorder=5)
        top.set(ylabel=unit, title=RUN_LABELS[winner] + "模型的" + ("损失" if metric == "loss" else "准确率"))
        for (name, history), color, style in zip(histories.items(), COLORS, (":", "--", "-")):
            bottom.plot(
                [int(row["epoch"]) for row in history],
                [float(row[f"val_{metric}"]) * scale for row in history],
                label=RUN_LABELS[name], color=color, linestyle=style, linewidth=1.9,
            )
        bottom.set(xlabel="训练轮次", ylabel=unit, title="各组验证" + ("损失" if metric == "loss" else "准确率"))
        for axis in (top, bottom):
            last = max(int(history[-1]["epoch"]) for history in histories.values())
            axis.set_xticks(sorted({1, last, *(range(6, last, 6))}))
            axis.grid(axis="y", alpha=0.22)
            axis.legend(loc="upper right" if metric == "loss" else "lower right", frameon=False)
    figure.savefig(output / "training_curves.png", dpi=280)
    plt.close(figure)


def plot_test_summary(output, metrics):
    figure, (accuracy, errors) = plt.subplots(1, 2, figsize=(9.2, 3.45), layout="constrained")
    rates = sorted(metrics["per_class_accuracy"].items(), key=lambda item: -item[1])
    names = [CLASS_LABELS[name] for name, _ in rates]
    values = [rate * 100 for _, rate in rates]
    accuracy.barh(names, values, color=["#b45129" if name == "猫" else "#007473" for name in names])
    accuracy.axvline(metrics["accuracy"] * 100, color="#32465b", linestyle="--", linewidth=1.1)
    for row, score in enumerate(values):
        accuracy.text(108, row, f"{score:.1f}%", va="center", ha="right")
    accuracy.set(xlim=(0, 109), xticks=(0, 25, 50, 75, 100), xlabel="准确率（%）", title="各类别测试准确率")

    pairs = metrics["top_confusions"][:5]
    directions = [f"{CLASS_LABELS[pair['true']]} → {CLASS_LABELS[pair['predicted']]}" for pair in pairs]
    counts = [pair["count"] for pair in pairs]
    errors.barh(directions, counts, color=["#b45129"] * 2 + ["#607b97"] * (len(counts) - 2), height=.58)
    for row, count in enumerate(counts):
        errors.text(count + 1.4, row, str(count), va="center")
    errors.set(xlim=(0, max(counts) + 13), xlabel="错分样本数", title="最常见的五个错分方向")
    for axis in (accuracy, errors):
        axis.invert_yaxis()
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=.2)
        axis.tick_params(axis="y", length=0)
    figure.savefig(output / "test_summary.png", dpi=280)
    plt.close(figure)


def gradcam(model, layer, image, target):
    cache = []
    hook = layer.register_forward_hook(lambda _layer, _args, output: cache.append(output))
    try:
        logits = model(image)
        features = cache[0]
        gradient, = torch.autograd.grad(logits[0, target], features)
    finally:
        hook.remove()
    weights = gradient.detach().mean(dim=(2, 3), keepdim=True)
    positive = (features.detach() * weights).sum(dim=1, keepdim=True).relu()
    heat = F.interpolate(positive, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (heat / heat.max().clamp_min(1e-12)).numpy(), int(logits.argmax(1).item())


def plot_examples(results, output, data_dir, indices, winner):
    errors = {int(row["test_index"]): row for row in read_csv(results / "errors.csv")}
    if missing := set(indices).difference(errors):
        raise SystemExit(f"以下编号不在错分记录内：{sorted(missing)}")
    data = CIFAR10(data_dir, train=False, download=True)
    model = SmallCNN(RUNS[winner][1]).eval()
    model.load_state_dict(torch.load(results / f"{winner}.pt", map_location="cpu", weights_only=True))
    layer = [block for block in model.features if isinstance(block, nn.Conv2d)][-1]
    batches = ImageBatches(data, np.asarray(indices), torch.device("cpu"), 1)
    figure, axes = plt.subplots(2, len(indices), figsize=(2.3 * len(indices), 3.75),
                                squeeze=False, layout="constrained")
    for column, (index, (image, label)) in enumerate(zip(indices, batches.iterate(), strict=True)):
        row = errors[index]
        predicted = data.classes.index(row["predicted"])
        heat, check = gradcam(model, layer, image, predicted)
        if data.classes[label.item()] != row["true"] or check != predicted:
            raise ValueError(f"样本 {index} 的标签或权重预测与实验记录不符")
        original, activation = axes[:, column]
        for axis in (original, activation):
            axis.imshow(data.data[index], interpolation="nearest")
            axis.set_axis_off()
        original.set_title(f"#{index}  {CLASS_LABELS[row['true']]} → {CLASS_LABELS[row['predicted']]}\n"
                           f"预测概率 {float(row['predicted_probability']):.2%}")
        activation.imshow(heat, cmap="inferno", alpha=0.72 * heat, vmin=0, vmax=1,
                          interpolation="bilinear")
    figure.savefig(output / "error_examples.png", dpi=280)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--examples", type=int, nargs="+")
    parser.add_argument("--font", type=Path, help="支持中文的字体文件")
    args = parser.parse_args()
    configure_font(args.font)
    metrics = json.loads((args.results / "test_metrics.json").read_text(encoding="utf-8"))
    validation = json.loads((args.results / "validation.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    plot_curves(args.results, args.output, metrics, validation)
    plot_test_summary(args.output, metrics)
    if args.examples:
        plot_examples(args.results, args.output, args.data, args.examples, metrics["model"])


if __name__ == "__main__":
    main()
