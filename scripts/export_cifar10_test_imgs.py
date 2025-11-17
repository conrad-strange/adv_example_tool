#!/usr/bin/env python3
"""
从本地 CIFAR-10 测试集导出 10 张标准测试图片到 d:\adv_defense_tool\img\cifar10\
"""
from pathlib import Path
import pickle
from PIL import Image
import numpy as np

def main():
    repo_root = Path(__file__).resolve().parents[1]
    test_batch = repo_root / "data" / "cifar-10-batches-py" / "test_batch"
    out_dir = repo_root / "img" / "cifar10"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(test_batch, "rb") as f:
        d = pickle.load(f, encoding="latin1")

    data = d["data"]          # (10000, 3072)
    labels = d["labels"]      # list of 0-9

    for idx in range(10):
        img_arr = data[idx].reshape(3, 32, 32).transpose(1, 2, 0)  # CHW -> HWC
        img_arr = (img_arr * 255).astype(np.uint8)
        img = Image.fromarray(img_arr, mode="RGB")
        lbl = labels[idx]
        save_path = out_dir / f"cifar10_test_{idx:02d}_lbl{lbl}.png"
        img.save(save_path)
        print(f"Saved: {save_path}")

if __name__ == "__main__":
    main()