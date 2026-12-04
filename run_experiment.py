"""Train CIFAR-10 CNNs on a fixed split and evaluate the validation winner."""

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10


ROOT = Path(__file__).resolve().parent
SEED = 42
RUNS = {
    "plain": (False, False),
    "augmented": (True, False),
    "attention": (True, True),
}


class ChannelAttention(nn.Module):
    """Squeeze each channel spatially and learn its sample-specific weight."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // 8),
            nn.ReLU(),
            nn.Linear(channels // 8, channels),
            nn.Sigmoid(),
        )

    def forward(self, features):
        weights = self.gate(features.mean(dim=(2, 3)))
        return features * weights[:, :, None, None]


class SmallCNN(nn.Module):
    def __init__(self, attention):
        super().__init__()
        layers = []
        incoming = 3
        for channels in (48, 96, 192):
            for _ in range(2):
                layers.extend([
                    nn.Conv2d(incoming, channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ])
                incoming = channels
            if attention:
                layers.append(ChannelAttention(channels))
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        # A 2x2 output keeps coarse spatial information in the classifier.
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(192 * 2 * 2, 10),
        )

    def forward(self, images):
        return self.head(self.features(images))


def stratified_indices(targets):
    generator = np.random.default_rng(SEED)
    labels = np.asarray(targets)
    train, valid = [], []
    for label in range(10):
        indices = generator.permutation(np.flatnonzero(labels == label))
        valid.extend(indices[:500])
        train.extend(indices[500:])
    return generator.permutation(train), np.sort(valid)


class ImageBatches:
    """Keep uint8 CIFAR data on the selected device and preprocess by batch."""

    def __init__(self, dataset, indices, device, batch_size, augment=False):
        self.pixels = torch.as_tensor(dataset.data[indices], device=device)
        self.targets = torch.as_tensor(np.asarray(dataset.targets)[indices], device=device)
        self.batch_size = batch_size
        self.augment = augment
        self.device = device
        if augment:
            coordinates = torch.arange(32, device=device) + torch.arange(-4, 5, device=device)[:, None]
            # Each row maps a crop offset into the original image under reflection padding.
            self.crops = torch.where(coordinates >= 32, 62 - coordinates, coordinates.abs())

    def __len__(self):
        return math.ceil(len(self.targets) / self.batch_size)

    def iterate(self, order_generator=None, augment_generator=None):
        if order_generator is None:
            order = torch.arange(len(self.targets), device=self.device)
        else:
            order = torch.randperm(
                len(self.targets), generator=order_generator, device=self.device
            )
        for indices in order.split(self.batch_size):
            if self.augment:
                offsets = torch.randint(
                    9, (2, len(indices)), device=self.device, generator=augment_generator
                )
                flips = torch.rand(
                    len(indices), 1, device=self.device, generator=augment_generator
                ) < 0.5
                rows, cols = self.crops[offsets].unbind()
                cols = torch.where(flips, cols.flip(dims=(1,)), cols)
                pixels = self.pixels[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
            else:
                pixels = self.pixels[indices]
            # Equivalent to scaling to [0, 1], then Normalize(mean=.5, std=.5).
            images = pixels.permute(0, 3, 1, 2).float().mul_(2.0 / 255).sub_(1)
            yield images, self.targets[indices]


def run_epoch(model, batches, optimizer=None, scaler=None, generators=(), predictions=False,
              label_smoothing=0.0):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, device=batches.device)
    labels, scores = [], []
    with torch.set_grad_enabled(training):
        for images, targets in batches.iterate(*generators):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=batches.device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            totals[0].add_(loss.detach() * len(targets))
            totals[1].add_((logits.detach().argmax(dim=1) == targets).sum())
            if predictions:
                labels.append(targets)
                scores.append(logits.float().softmax(dim=1))
    loss, correct = totals.cpu().tolist()
    count = len(batches.targets)
    metrics = {"loss": loss / count, "accuracy": correct / count}
    if predictions:
        return metrics, torch.cat(labels).cpu().numpy(), torch.cat(scores).cpu().numpy()
    return metrics


def save_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def save_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def result_key(metrics):
    return metrics["accuracy"], -metrics["loss"]


def fit(args, device):
    data = CIFAR10(args.data, train=True, download=True)
    train_indices, valid_indices = stratified_indices(data.targets)
    save_csv(args.output / "split.csv", ("split", "official_train_index"), (
        (name, index)
        for name, indices in (("train", train_indices), ("validation", valid_indices))
        for index in indices
    ))
    valid = ImageBatches(data, valid_indices, device, args.batch_size)
    save_json(args.output / "environment.json", {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "precision": "AMP FP16" if device.type == "cuda" else "FP32",
        "seed": SEED,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
    })
    summary = {}
    for name in args.runs:
        augment, attention = RUNS[name]
        torch.manual_seed(SEED)
        order = torch.Generator(device=device).manual_seed(SEED + 1)
        transforms = torch.Generator(device=device).manual_seed(SEED + 2)
        train = ImageBatches(data, train_indices, device, args.batch_size, augment)
        model = SmallCNN(attention).to(device=device, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=0.00003
        )
        history = []
        best = {"accuracy": -1.0, "loss": float("inf")}
        print(f"Training {name} on {device}: {len(train_indices)} train / {len(valid_indices)} val")
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_scores = run_epoch(model, train, optimizer, scaler, (order, transforms))
            valid_scores = run_epoch(model, valid)
            if result_key(valid_scores) > result_key(best):
                best = {"epoch": epoch, **valid_scores}
                torch.save(model.state_dict(), args.output / f"{name}.pt")
            elapsed = time.perf_counter() - start
            history.append((
                epoch, lr, train_scores["loss"], train_scores["accuracy"],
                valid_scores["loss"], valid_scores["accuracy"], elapsed
            ))
            save_csv(args.output / f"{name}_history.csv", (
                "epoch", "learning_rate", "train_loss", "train_accuracy",
                "val_loss", "val_accuracy", "seconds",
            ), history)
            print(
                f"{name:>9} {epoch:02d}/{args.epochs}: "
                f"train {train_scores['loss']:.4f}/{train_scores['accuracy']:.2%}  "
                f"val {valid_scores['loss']:.4f}/{valid_scores['accuracy']:.2%}  "
                f"lr {lr:.6f}  {elapsed:.1f}s"
            )
            scheduler.step()
        summary[name] = {
            **best,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": sum(row[-1] for row in history),
        }
        del train, model, optimizer, scaler, scheduler
    save_json(args.output / "validation.json", summary)


def evaluate(args, device):
    summary = json.loads((args.output / "validation.json").read_text(encoding="utf-8"))
    name = max(summary, key=lambda candidate: result_key(summary[candidate]))
    data = CIFAR10(args.data, train=False, download=True)
    test = ImageBatches(data, np.arange(len(data)), device, args.batch_size)
    model = SmallCNN(RUNS[name][1]).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(args.output / f"{name}.pt", map_location=device, weights_only=True))
    metrics, labels, scores = run_epoch(model, test, predictions=True)
    predicted = scores.argmax(axis=1)
    matrix = np.bincount(10 * labels + predicted, minlength=100).reshape(10, 10)
    per_class = matrix.diagonal() / matrix.sum(axis=1)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = sorted(
        ((int(off_diagonal[i, j]), i, j) for i, j in zip(*off_diagonal.nonzero())),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    samples = [
        (i, data.classes[true], data.classes[guess], float(scores[i, guess]), float(scores[i, true]))
        for i, (true, guess) in enumerate(zip(labels, predicted))
    ]
    save_csv(args.output / "test_predictions.csv", (
        "test_index", "true", "predicted", "predicted_probability", "true_probability",
    ), samples)
    errors = sorted((row for row in samples if row[1] != row[2]), key=lambda row: -row[3])
    save_csv(args.output / "errors.csv", (
        "test_index", "true", "predicted", "predicted_probability", "true_probability",
    ), errors)
    save_csv(args.output / "confusion_matrix.csv", ("true/predicted", *data.classes), (
        (name, *row) for name, row in zip(data.classes, matrix)
    ))
    result = {
        "model": name,
        "epoch": summary[name]["epoch"],
        **metrics,
        "correct": int(matrix.trace()),
        "test_count": int(matrix.sum()),
        "per_class_accuracy": dict(zip(data.classes, per_class.tolist())),
        "top_confusions": [
            {"true": data.classes[i], "predicted": data.classes[j], "count": count}
            for count, i, j in pairs[:12]
        ],
    }
    save_json(args.output / "test_metrics.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "all"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--runs", nargs="+", choices=tuple(RUNS), default=list(RUNS))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable with this PyTorch installation")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("train", "all"):
        fit(args, device)
    if args.stage in ("evaluate", "all"):
        evaluate(args, device)


if __name__ == "__main__":
    main()
