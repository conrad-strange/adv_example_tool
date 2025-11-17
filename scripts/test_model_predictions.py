import sys
from pathlib import Path
import torch
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.model.models import build_model

def test_model_various_images():
    """测试模型对不同图片的预测结果"""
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
    
    # 创建几个不同的测试图片
    test_cases = [
        ("全黑图片", np.zeros((28, 28), dtype=np.uint8)),
        ("全白图片", np.ones((28, 28), dtype=np.uint8) * 255),
        ("随机噪声", np.random.randint(0, 256, (28, 28), dtype=np.uint8)),
        ("中心白块", np.zeros((28, 28), dtype=np.uint8)),
    ]
    
    # 为中心白块创建特殊图案
    test_cases[3][1][10:18, 10:18] = 255
    
    print("\n测试不同图片的预测结果:")
    print("-" * 50)
    
    for name, img_array in test_cases:
        # 预处理图片
        img = Image.fromarray(img_array, mode="L")
        arr = img_array.astype(np.float32) / 255.0
        arr = arr[None, None, :, :]  # 添加batch和channel维度
        x = torch.from_numpy(arr).to(device)
        
        # 获取预测
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1).item()
            confidence = probs[0, pred].item()
        
        print(f"{name:12} -> 预测: {pred}, 置信度: {confidence:.4f}")
        print(f"             各类别概率: {probs[0].cpu().numpy()}")
        print()

if __name__ == "__main__":
    test_model_various_images()