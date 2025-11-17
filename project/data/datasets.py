from pathlib import Path
import pickle
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset


class MNISTCsvDataset(Dataset):
    def __init__(self, csv_path: Path):
        df = pd.read_csv(csv_path)
        data = df.values
        labels = data[:, 0].astype(np.int64)
        images = data[:, 1:].astype(np.float32).reshape(-1, 1, 28, 28) / 255.0
        self.x = torch.from_numpy(images)
        self.y = torch.from_numpy(labels)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class CIFAR10BatchesDataset(Dataset):
    def __init__(self, root_dir: Path, split: str):
        assert split in {"train", "test"}
        files = (
            [root_dir / f"data_batch_{i}" for i in range(1, 6)]
            if split == "train"
            else [root_dir / "test_batch"]
        )
        xs, ys = [], []
        for f in files:
            with open(f, "rb") as fo:
                entry = pickle.load(fo, encoding="latin1")
                data = entry["data"]  # shape (10000, 3072)
                labels = entry["labels"]
                xs.append(data)
                ys.extend(labels)
        x = np.vstack(xs).astype(np.float32)
        x = x.reshape(-1, 3, 32, 32) / 255.0
        y = np.array(ys, dtype=np.int64)
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def load_iris_csv(csv_path: Path) -> TensorDataset:
    df = pd.read_csv(csv_path)
    # Map class strings to indices
    classes = sorted(df["class"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = df["class"].map(class_to_idx).astype(np.int64).values
    X = df.drop(columns=["class"]).astype(np.float32).values
    # Standardize features
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-6
    X = (X - mean) / std
    x_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    return TensorDataset(x_t, y_t)


def get_dataloaders(
    dataset: str,
    data_dir: Path,
    batch_size: int = 64,
    num_workers: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    ds = dataset.lower()
    if ds == "mnist":
        train_csv = data_dir / "mnist" / "mnist_train.csv"
        test_csv = data_dir / "mnist" / "mnist_test.csv"
        train_ds = MNISTCsvDataset(train_csv)
        test_ds = MNISTCsvDataset(test_csv)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_loader, test_loader
    elif ds == "cifar10":
        root = data_dir / "cifar-10-batches-py"
        train_ds = CIFAR10BatchesDataset(root, split="train")
        test_ds = CIFAR10BatchesDataset(root, split="test")
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_loader, test_loader
    elif ds == "iris":
        iris_csv = data_dir / "iris" / "iris.csv"
        ds = load_iris_csv(iris_csv)
        # Split into 80/20 train/test
        n = len(ds.tensors[0])
        idx = int(n * 0.8)
        train_ds = TensorDataset(ds.tensors[0][:idx], ds.tensors[1][:idx])
        test_ds = TensorDataset(ds.tensors[0][idx:], ds.tensors[1][idx:])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_loader, test_loader
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def get_dataloader(cfg) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Convenience wrapper that reads fields from cfg.

    Expected cfg fields: dataset, data_dir, batch_size, num_workers.
    """
    dataset = str(getattr(cfg, "dataset"))
    data_dir = Path(getattr(cfg, "data_dir"))
    batch_size = int(getattr(cfg, "batch_size", 64))
    # cfg.get(...) exists for our Config, fallback to attribute for dict-like
    num_workers = int(getattr(cfg, "num_workers", 0)) if hasattr(cfg, "get") else int(getattr(cfg, "num_workers", 0))
    return get_dataloaders(dataset, data_dir, batch_size=batch_size, num_workers=num_workers)