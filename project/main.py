import sys
from pathlib import Path
from pprint import pprint
import random

import numpy as np
import torch

# 確保導入頂層 `config` 而非 `project/config`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_config
from project.data.datasets import get_dataloader
from project.model.models import build_model
from project.attacks.runner import evaluate_accuracy, evaluate_adversarial


def setup_device(device_str: str) -> torch.device:
    desired = device_str.lower()
    if desired.startswith("cuda"):
        if torch.cuda.is_available():
            # 支持 "cuda" 或 "cuda:0" 等寫法
            dev = torch.device(desired if ":" in desired else "cuda:0")
            torch.backends.cudnn.benchmark = True
            name = torch.cuda.get_device_name(dev)
            print(f"[device] Using GPU: {name} @ {dev}")
            return dev
        else:
            print("[device] CUDA 不可用，回退到 CPU。")
            return torch.device("cpu")
    # 默認 CPU
    print("[device] Using CPU")
    return torch.device("cpu")


def set_global_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[seed] set to {seed}, deterministic={deterministic}")


def main(argv=None):
    cfg = get_config(argv)
    print("[config] summary:")
    pprint(cfg.as_dict())

    # 設備初始化（優先使用 GPU）
    device = setup_device(cfg.device)
    set_global_seed(cfg.seed, deterministic=False)
    # 數據加載
    data_dir = Path(cfg.data_dir)
    train_loader, test_loader = get_dataloader(cfg)

    # 模型構建
    num_classes = 10 if cfg.dataset.lower() in ("mnist", "cifar10") else 3
    model = build_model(getattr(cfg, "model", None), cfg.dataset, num_classes=num_classes).to(device)
    print(f"[model] {model.__class__.__name__} on {device}")

    def _load_state_dict(path: str):
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            if "state_dict" in obj and isinstance(obj["state_dict"], dict):
                return obj["state_dict"]
            for k in ("model", "net", "weights"):
                if k in obj and isinstance(obj[k], dict):
                    return obj[k]
            return obj
        raise ValueError("unsupported weight format")

    weights_path = cfg.get("weights")
    skip_train = bool(cfg.get("skip_train", False))
    if weights_path:
        try:
            sd = _load_state_dict(weights_path)
            model.load_state_dict(sd, strict=False)
            print(f"[model] loaded weights: {weights_path}")
            skip_train = True
        except Exception as e:
            print(f"[model] failed to load weights: {e}")

    # 訓練設定
    epochs = int(cfg.get("train", {}).get("epochs", 1))
    lr = float(cfg.get("train", {}).get("lr", 1e-3))
    wd = float(cfg.get("train", {}).get("weight_decay", 0.0))
    train_max_batches = cfg.get("train_max_batches")
    test_max_batches = cfg.get("test_max_batches")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    criterion = torch.nn.CrossEntropyLoss()

    # 簡單訓練循環
    if not skip_train:
        for ep in range(epochs):
            model.train()
            running_loss = 0.0
            for i, (x, y) in enumerate(train_loader):
                if train_max_batches is not None and i >= int(train_max_batches):
                    break
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            avg_loss = running_loss / max(1, i + 1)
            print(f"[train] epoch {ep+1}/{epochs}, loss={avg_loss:.4f}")

    # 乾淨評估
    clean_acc = evaluate_accuracy(model, test_loader, device, max_batches=test_max_batches)
    print(f"[eval] clean accuracy: {clean_acc*100:.2f}%")

    # 對抗評估
    atk_name = cfg.get("attack", "fgsm")
    atk_params = cfg.get("attack_params", {})
    eps = float(atk_params.get("eps", 0.3))
    steps = int(atk_params.get("steps", 40))
    try:
        adv_acc = evaluate_adversarial(model, test_loader, device, atk_name, eps, steps, max_batches=test_max_batches)
        print(f"[eval] adversarial ({atk_name}, eps={eps}, steps={steps}) accuracy: {adv_acc*100:.2f}%")
    except Exception as e:
        print(f"[eval] adversarial evaluation skipped: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])