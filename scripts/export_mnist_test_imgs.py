#!/usr/bin/env python3
"""
从本地 MNIST CSV 导出 10 张标准测试图片到 d:\adv_defense_tool\img\mnist\
"""
from pathlib import Path
import pandas as pd
from PIL import Image

def main():
    repo_root = Path(__file__).resolve().parents[1]
    csv_path = repo_root / "data" / "mnist" / "mnist_test.csv"
    out_dir   = repo_root / "img" / "mnist"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    for idx in range(10):
        label, *pixels = df.iloc[idx]
        arr = (pd.Series(pixels).values.reshape(28, 28)).astype("uint8")
        img = Image.fromarray(arr, mode="L")
        save_path = out_dir / f"mnist_test_{idx:02d}_lbl{label}.png"
        img.save(save_path)
        print(f"Saved: {save_path}")

if __name__ == "__main__":
    main()