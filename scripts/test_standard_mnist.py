import sys
from pathlib import Path
import torch
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.model.models import build_model
from project.data.datasets import MNISTCsvDataset

def test_with_standard_mnist():
    """使用标准MNIST测试图片验证模型"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 加载MNIST模型和权重
    model = build_model("lenet", "mnist", num_classes=10).to(device)
    weight_path = ROOT / "weights" / "mnist_lenet.pt"
    
    if weight_path.exists():
        state = torch.load(weight_path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        print(f"成功加载权重: {weight_path}")
    else:
        print(f"警告: 未找到权重文件 {weight_path}")
    
    model.eval()
    
    # 加载测试数据集
    test_csv = ROOT / "data" / "mnist" / "mnist_test.csv"
    test_dataset = MNISTCsvDataset(test_csv)
    
    print("\n使用标准MNIST测试图片验证:")
    print("-" * 50)
    
    # 测试前10张图片
    for i in range(min(10, len(test_dataset))):
        x, y_true = test_dataset[i]
        x_input = x.unsqueeze(0).to(device)  # 添加batch维度
        
        # 获取预测
        with torch.no_grad():
            logits = model(x_input)
            probs = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1).item()
            confidence = probs[0, pred].item()
        
        # 将张量转换为图片数组用于显示
        img_array = (x.squeeze().numpy() * 255).astype(np.uint8)
        
        print(f"图片 {i}: 真实标签={y_true.item()}, 预测={pred}, 置信度={confidence:.4f}")
        if pred == y_true.item():
            print("  ✓ 预测正确")
        else:
            print("  ✗ 预测错误")
        print()

if __name__ == "__main__":
    test_with_standard_mnist()