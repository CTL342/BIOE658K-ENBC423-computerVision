import os
import time
import copy
import csv
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =======================================================================
# 1. Self-Contained MBV2_CA Architecture (Hou et al., CVPR 2021)
# =======================================================================

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, groups=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // groups)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv3 = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.relu = h_swish()

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.relu(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        x_h = self.conv2(x_h).sigmoid().expand(-1, -1, h, w)
        x_w = self.conv3(x_w).sigmoid().expand(-1, -1, h, w)
        return identity * x_w * x_h


def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def conv_3x3_bn(inp, oup, stride):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True)
    )


def conv_1x1_bn(inp, oup):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True)
    )


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, reduction=32):
        super().__init__()
        hidden_dim = round(inp * expand_ratio)
        self.identity = stride == 1 and inp == oup
        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                CoordAtt(hidden_dim, hidden_dim, groups=reduction),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        y = self.conv(x)
        return x + y if self.identity else y


class MBV2_CA(nn.Module):
    def __init__(self, num_classes=1000, width_mult=1.0, reduction=32):
        super().__init__()
        self.cfgs = [
            [1,  16, 1, 1],
            [6,  24, 2, 2],
            [6,  32, 3, 2],
            [6,  64, 4, 2],
            [6,  96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        input_channel = _make_divisible(32 * width_mult, 8)
        layers = [conv_3x3_bn(3, input_channel, 2)]
        for t, c, n, s in self.cfgs:
            output_channel = _make_divisible(c * width_mult, 8)
            for i in range(n):
                layers.append(InvertedResidual(input_channel, output_channel, s if i == 0 else 1, t, reduction))
                input_channel = output_channel
        self.features = nn.Sequential(*layers)
        output_channel = _make_divisible(1280 * width_mult, 8) if width_mult > 1.0 else 1280
        self.conv = conv_1x1_bn(input_channel, output_channel)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(output_channel, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.conv(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# =======================================================================
# 2. Data, Pruning & Evaluation Pipeline
# =======================================================================

def get_dataloaders(data_dir, batch_size=64, workers=4):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_ds = datasets.ImageFolder(
        os.path.join(data_dir, "train"),
        transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    )
    val_ds = datasets.ImageFolder(
        os.path.join(data_dir, "val"),
        transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, val_loader, len(train_ds.classes)


def load_pretrained_ca(ckpt_path, num_classes=10, device="cuda"):
    model = MBV2_CA(num_classes=1000, width_mult=1.0, reduction=32)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    nn.init.normal_(model.classifier.weight, 0, 0.01)
    nn.init.zeros_(model.classifier.bias)
    return model.to(device)


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    correct, total = 0, 0
    for images, targets in val_loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    return 100.0 * correct / total


def fine_tune(model, train_loader, val_loader, epochs, lr, device, tag):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=4e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        for images, targets in train_loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
        scheduler.step()
        acc = evaluate(model, val_loader, device)
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | Top-1 Acc: {acc:.2f}% (Best: {best_acc:.2f}%)", flush=True)

    model.load_state_dict(best_state)
    return best_acc


def apply_structured_pruning(model, amount):
    if amount <= 0.0:
        return
    for module in model.modules():
        if isinstance(module, nn.Conv2d) and module.groups == 1:
            prune.ln_structured(module, name="weight", amount=amount, n=1, dim=0)
            prune.remove(module, "weight")


def count_nonzero_params(model):
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(torch.count_nonzero(p).item() for p in model.parameters())
    return nonzero, total


@torch.no_grad()
def measure_latency_ms(model, device, runs=100):
    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(15):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return ((time.perf_counter() - start) / runs) * 1000.0


def save_plot(rows, plot_path="ca_prune_plot.png"):
    sparsities = [r["Target Sparsity (%)"] for r in rows]
    accs = [r["Post-Tune Top-1 Acc (%)"] for r in rows]
    params = [r["Active Params (M)"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.set_xlabel("Filter Pruning Sparsity (%)")
    ax1.set_ylabel("Top-1 Accuracy (%)", color="#1f77b4")
    ax1.plot(sparsities, accs, marker="o", linewidth=2.2, color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_ylim(max(0, min(accs) - 5), 100.0)
    ax1.grid(True, linestyle="--", alpha=0.4)
    for x, y in zip(sparsities, accs):
        ax1.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Active Parameters (M)", color="#d62728")
    ax2.plot(sparsities, params, marker="s", linestyle="--", linewidth=2, color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    plt.title("Pretrained MBV2-CA: Structured Pruning vs. Top-1 Accuracy")
    fig.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./imagenette2-320")
    parser.add_argument("--weights", type=str, default="./mbv2_ca.pth")
    parser.add_argument("--base-epochs", type=int, default=12)
    parser.add_argument("--tune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ckpt-dir", type=str, default="./ca_prune_ckpts")
    parser.add_argument("--csv-out", type=str, default="ca_prune_results.csv")
    parser.add_argument("--plot-out", type=str, default="ca_prune_plot.png")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    train_loader, val_loader, num_classes = get_dataloaders(args.data_dir, args.batch_size)

    print("Adapting pretrained mbv2_ca.pth to ImageNette-320...", flush=True)
    base_model = load_pretrained_ca(args.weights, num_classes=num_classes, device=device)
    base_acc = fine_tune(base_model, train_loader, val_loader, epochs=args.base_epochs, lr=0.005, device=device, tag="Pretrained-0%")
    torch.save(base_model.state_dict(), os.path.join(args.ckpt_dir, "ca_prune_0.pth"))

    rows = []
    for sp in [0.0, 0.20, 0.40, 0.60]:
        model = copy.deepcopy(base_model)
        if sp > 0.0:
            apply_structured_pruning(model, amount=sp)
            pre_acc = evaluate(model, val_loader, device)
            post_acc = fine_tune(model, train_loader, val_loader, epochs=args.tune_epochs, lr=0.002, device=device, tag=f"Pruned-{int(sp*100)}%")
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, f"ca_prune_{int(sp*100)}.pth"))
        else:
            pre_acc = base_acc
            post_acc = base_acc

        nonzero, total = count_nonzero_params(model)
        latency = measure_latency_ms(model, device)
        rows.append({
            "Target Sparsity (%)": int(sp * 100),
            "Overall Weight Sparsity (%)": round(100.0 * (1.0 - nonzero / total), 2),
            "Active Params (M)": round(nonzero / 1e6, 3),
            "Pre-Tune Top-1 Acc (%)": round(pre_acc, 2),
            "Post-Tune Top-1 Acc (%)": round(post_acc, 2),
            "Inference Latency (ms)": round(latency, 2),
        })

    with open(args.csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    save_plot(rows, args.plot_out)
    print(f"\nDone! Saved {args.csv_out} and {args.plot_out}", flush=True)


if __name__ == "__main__":
    main()
