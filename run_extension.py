"""Compare MobileNetV3-Small initialization, augmentation, and loss on the validation split."""

import argparse
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from run_experiment import ImageBatches, SEED, result_key, run_epoch, save_csv, save_json, stratified_indices

ROOT = Path(__file__).resolve().parent
RUNS = {
    "random_crop_flip_ce": (False, "crop_flip", 0.0),
    "pretrained_crop_flip_ce": (True, "crop_flip", 0.0),
    "pretrained_flip_ce": (True, "flip", 0.0),
    "pretrained_crop_flip_smooth": (True, "crop_flip", 0.1),
}
PATIENCE = 2
MIN_GAIN = 0.003


class MobileBatches(ImageBatches):
    """Apply CIFAR augmentation before resizing and ImageNet normalization."""

    def __init__(self, dataset, indices, device, batch_size, augmentation="none"):
        super().__init__(dataset, indices, device, batch_size, augment=augmentation == "crop_flip")
        self.augmentation = augmentation
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def iterate(self, order_generator=None, augment_generator=None):
        for images, labels in super().iterate(order_generator, augment_generator):
            if self.augmentation == "flip":
                flip = torch.rand((len(images), 1, 1, 1), device=self.device, generator=augment_generator) < .5
                images = torch.where(flip, images.flip((-1,)), images)
            images = F.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)
            images = (images.mul_(0.5).add_(0.5) - self.mean) / self.std
            yield images.contiguous(memory_format=torch.channels_last), labels


def fit_one(name, data, train_indices, valid, args, device):
    pretrained, augmentation, smoothing = RUNS[name]
    torch.manual_seed(SEED)
    order = torch.Generator(device=device).manual_seed(SEED + 1)
    transforms = torch.Generator(device=device).manual_seed(SEED + 2)
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)
    model = model.to(device=device, memory_format=torch.channels_last)
    train = MobileBatches(data, train_indices, device, args.batch_size, augmentation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00003)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    fields = ("epoch", "learning_rate", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds")
    history = []
    best = {"accuracy": -1.0, "loss": float("inf")}
    reference, stale = -1.0, 0
    stop = "max_epochs"
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        trained = run_epoch(model, train, optimizer, scaler, (order, transforms), label_smoothing=smoothing)
        checked = run_epoch(model, valid)  # Common unsmoothed validation loss.
        if result_key(checked) > result_key(best):
            best = {"epoch": epoch, **checked}
            torch.save(model.state_dict(), args.output / f"{name}.pt")
        elapsed = time.perf_counter() - start
        history.append((epoch, lr, trained["loss"], trained["accuracy"],
                        checked["loss"], checked["accuracy"], elapsed))
        save_csv(args.output / f"{name}_history.csv", fields, history)
        print(f"{name} {epoch}/{args.epochs}: val {checked['accuracy']:.2%} loss {checked['loss']:.4f} ({elapsed:.1f}s)")
        if checked["accuracy"] >= reference + MIN_GAIN:
            reference, stale = checked["accuracy"], 0
        else:
            stale += 1
        if stale >= PATIENCE and epoch < args.epochs:
            stop = "early"
            break
        scheduler.step()
    return {
        **best, "epochs_run": len(history), "stop": stop, "pretrained": pretrained,
        "augmentation": augmentation, "label_smoothing": smoothing,
        "parameters": sum(param.numel() for param in model.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "extension")
    parser.add_argument("--runs", nargs="+", choices=tuple(RUNS), default=list(RUNS))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch-size must be positive")
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable with this PyTorch installation")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=True)
    data = CIFAR10(args.data, train=True, download=True)
    train_indices, valid_indices = stratified_indices(data.targets)
    valid = MobileBatches(data, valid_indices, device, args.batch_size)
    save_json(args.output / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "seed": SEED, "batch_size": args.batch_size, "max_epochs": args.epochs,
        "patience": PATIENCE, "minimum_accuracy_gain": MIN_GAIN, "image_size": 64,
    })
    summary = {}
    for name in args.runs:
        summary[name] = fit_one(name, data, train_indices, valid, args, device)
        save_json(args.output / "validation.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
