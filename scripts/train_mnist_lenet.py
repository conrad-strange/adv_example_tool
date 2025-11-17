import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.data.datasets import get_dataloaders
from project.model.models import build_model
from project.attacks.runner import evaluate_accuracy


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--target_acc", type=float, default=0.90)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = torch.cuda.is_available()

    train_loader, test_loader = get_dataloaders(
        dataset="mnist",
        data_dir=ROOT / "data",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model("lenet", "mnist", num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    for ep in range(args.max_epochs):
        model.train()
        total = 0
        loss_sum = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            total += x.size(0)
        avg_loss = loss_sum / max(1, total)
        acc = evaluate_accuracy(model, test_loader, device)
        print(f"epoch {ep+1}/{args.max_epochs} loss={avg_loss:.4f} acc={acc*100:.2f}%")
        if acc >= args.target_acc:
            break

    weights_dir = ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_path = weights_dir / "mnist_lenet.pt"
    torch.save(model.state_dict(), out_path)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()