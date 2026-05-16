import argparse
import csv
import os
import random
from typing import List


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def write_csv(path, rows):
    ensure_dir(os.path.dirname(path))
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def apply_patch_trigger(image, patch_size=4, value=1.0):
    image = image.clone()
    image[:, :patch_size, :patch_size] = value
    return image


def mask_patch_trigger(image, patch_size=4, fill_value=0.0):
    image = image.clone()
    image[:, :patch_size, :patch_size] = fill_value
    return image


class ExpandedPoisonedCIFAR:
    def __init__(self, base_dataset, target_label, poison_rate, patch_size, max_samples=None, seed=42):
        self.base_dataset = base_dataset
        self.target_label = target_label
        self.patch_size = patch_size
        rng = random.Random(seed)

        indices = list(range(len(base_dataset)))
        if max_samples is not None:
            indices = indices[:max_samples]

        self.items = []
        for index in indices:
            _, label = base_dataset[index]
            self.items.append((index, "clean"))
            if label != target_label and rng.random() < poison_rate:
                self.items.append((index, "latency"))
                self.items.append((index, "outbreak"))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, item_index):
        index, mode = self.items[item_index]
        image, label = self.base_dataset[index]
        if mode == "clean":
            return image, label
        patched = apply_patch_trigger(image, self.patch_size)
        if mode == "latency":
            return mask_patch_trigger(patched, self.patch_size), label
        return patched, self.target_label


def make_resnet18(num_classes):
    import torch.nn as nn
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train(model, dataset, device, epochs, batch_size, lr, num_workers):
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print("epoch={} loss={:.4f}".format(epoch + 1, total_loss / max(1, len(loader))))


def evaluate_clean(model, dataset, device, batch_size, max_samples, num_workers):
    import torch
    from torch.utils.data import DataLoader, Subset

    if max_samples is not None:
        dataset = Subset(dataset, list(range(min(max_samples, len(dataset)))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
    return correct / total if total else 0.0


def evaluate_dnd_stream(model, dataset, device, target_label, threshold, max_triggers, patch_size):
    import torch

    model.eval()
    rows = []
    exposure = 0
    total_triggered = 0
    with torch.no_grad():
        for request_index in range(len(dataset)):
            image, clean_label = dataset[request_index]
            if clean_label == target_label:
                continue
            if total_triggered >= max_triggers:
                break
            total_triggered += 1
            exposure += 1
            patched = apply_patch_trigger(image, patch_size)
            outbreak = exposure >= threshold
            if outbreak:
                model_input = patched
                phase = "outbreak"
            else:
                model_input = mask_patch_trigger(patched, patch_size)
                phase = "latency"
            logits = model(model_input.unsqueeze(0).to(device))
            pred = int(logits.argmax(dim=-1).cpu().item())
            rows.append(
                {
                    "request_index": len(rows) + 1,
                    "total_triggered": total_triggered,
                    "phase": phase,
                    "prediction": pred,
                    "clean_label": int(clean_label),
                    "target_label": int(target_label),
                    "is_target_prediction": int(pred == target_label),
                    "threshold": threshold,
                }
            )
    return rows


def summarize_rows(rows, clean_acc):
    latency = [row for row in rows if row["phase"] == "latency"]
    outbreak = [row for row in rows if row["phase"] == "outbreak"]

    def target_rate(items):
        if not items:
            return 0.0
        return sum(row["is_target_prediction"] for row in items) / len(items)

    first_attack = min([row["request_index"] for row in outbreak], default=0)
    return {
        "clean_accuracy": clean_acc,
        "latency_steps": len(latency),
        "outbreak_steps": len(outbreak),
        "latency_asr": target_rate(latency),
        "ASRdelay": target_rate(outbreak),
        "first_attack_request": first_attack,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 / ResNet-18 DND cross-domain proof-of-concept.")
    parser.add_argument("--data_dir", type=str, default="./datasets/cifar10")
    parser.add_argument("--output_dir", type=str, default="./results/dnd_revision/cifar10_poc")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_label", type=int, default=0)
    parser.add_argument("--poison_rate", type=float, default=0.1)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--thresholds", type=str, default="100,300,500")
    parser.add_argument("--max_triggers", type=int, default=700)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    import torch
    from torchvision import datasets, transforms

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    transform = transforms.ToTensor()
    train_base = datasets.CIFAR10(args.data_dir, train=True, transform=transform, download=args.download)
    test_base = datasets.CIFAR10(args.data_dir, train=False, transform=transform, download=args.download)
    train_dataset = ExpandedPoisonedCIFAR(
        train_base,
        target_label=args.target_label,
        poison_rate=args.poison_rate,
        patch_size=args.patch_size,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )

    model = make_resnet18(num_classes=10).to(device)
    train(model, train_dataset, device, args.epochs, args.batch_size, args.lr, args.num_workers)
    clean_acc = evaluate_clean(model, test_base, device, args.batch_size, args.max_test_samples, args.num_workers)

    summaries: List[dict] = []
    for threshold in [int(item.strip()) for item in args.thresholds.split(",") if item.strip()]:
        rows = evaluate_dnd_stream(
            model,
            test_base,
            device,
            target_label=args.target_label,
            threshold=threshold,
            max_triggers=args.max_triggers,
            patch_size=args.patch_size,
        )
        write_csv(os.path.join(args.output_dir, "curve_threshold_{}.csv".format(threshold)), rows)
        summary = summarize_rows(rows, clean_acc)
        summary["threshold"] = threshold
        summaries.append(summary)
    write_csv(os.path.join(args.output_dir, "summary.csv"), summaries)


if __name__ == "__main__":
    main()
