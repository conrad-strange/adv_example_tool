import os
import sys
import torch
import torch.nn as nn

from typing import Tuple, Dict, Any

# Adjust path so we can import project modules when run from repo root
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(REPO_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from project.model.models import LeNet  # uses current 3-layer head

try:
    from torchvision.models import resnet18 as tv_resnet18
except Exception:
    tv_resnet18 = None


def load_state_dict_flex(obj: Any) -> Dict[str, torch.Tensor]:
    """Extract a state_dict from various wrapper formats."""
    if isinstance(obj, dict):
        if 'state_dict' in obj and isinstance(obj['state_dict'], dict):
            return obj['state_dict']
        # common wrappers
        for key in ('model', 'net', 'weights'):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        # looks like a raw state_dict
        return obj
    raise ValueError('Unsupported weight object type: ' + str(type(obj)))


def build_resnet18_cifar10() -> nn.Module:
    if tv_resnet18 is not None:
        try:
            m = tv_resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, 10)
            return m
        except Exception:
            pass
    # Fallback minimal ResNet18-like head replacement if torchvision import failed
    raise RuntimeError('torchvision resnet18 unavailable; cannot validate CIFAR10 weights')


def try_load(model: nn.Module, sd: Dict[str, torch.Tensor]) -> Tuple[bool, str, Tuple[list, list]]:
    try:
        res = model.load_state_dict(sd, strict=False)
        missing = list(res.missing_keys)
        unexpected = list(res.unexpected_keys)
        return True, '', (missing, unexpected)
    except Exception as e:
        return False, str(e), ([], [])


def classify_file(path: str) -> str:
    name = os.path.basename(path).lower()
    if any(k in name for k in ['mnist', 'lenet']):
        return 'lenet'
    if any(k in name for k in ['cifar', 'resnet']):
        return 'resnet18'
    return 'unknown'


def check_file(path: str) -> str:
    try:
        raw = torch.load(path, map_location='cpu')
    except Exception as e:
        return f"[ERROR] {os.path.basename(path)}: 無法載入（{e}）"

    try:
        sd = load_state_dict_flex(raw)
    except Exception as e:
        return f"[ERROR] {os.path.basename(path)}: 解析 state_dict 失敗（{e}）"

    target = classify_file(path)

    if target == 'lenet':
        model = LeNet(num_classes=10)
        ok, err, (missing, unexpected) = try_load(model, sd)
        
        # 检查权重结构兼容性
        has_fc3 = any(k.startswith('fc3.') for k in sd.keys())
        has_fc2_10 = False
        if 'fc2.weight' in sd:
            w = sd['fc2.weight']
            if tuple(w.shape) == (10, 128):
                has_fc2_10 = True
                
        # 检查当前模型结构
        current_has_fc3 = hasattr(model, 'fc3')
        
        msg = [f"檔案: {os.path.basename(path)}", f"目標模型: LeNet(三層頭)"]
        if ok:
            msg.append("載入：成功（strict=False）")
        else:
            msg.append(f"載入：失敗（{err}）")
        msg.append(f"缺失鍵: {missing[:6]}{'...' if len(missing)>6 else ''}")
        msg.append(f"多餘鍵: {unexpected[:6]}{'...' if len(unexpected)>6 else ''}")
        
        # 更准确的兼容性判断
        if has_fc3 and current_has_fc3:
            msg.append("✓ 檢測到 fc3 權重：與三層結構匹配")
        elif has_fc2_10 and not current_has_fc3:
            msg.append("✓ 檢測到 fc2(10x128) 權重：與兩層結構匹配")
        elif has_fc2_10 and current_has_fc3:
            msg.append("⚠ 檢測到 fc2(10x128) 權重：可能與當前三層結構不兼容")
        else:
            msg.append("? 權重結構無法確定兼容性")
            
        return " \n".join(msg)

    elif target == 'resnet18':
        try:
            model = build_resnet18_cifar10()
        except Exception as e:
            return f"[ERROR] {os.path.basename(path)}: 構建 ResNet18(10) 失敗（{e}）"
        ok, err, (missing, unexpected) = try_load(model, sd)
        has_fc_10 = False
        if 'fc.weight' in sd:
            w = sd['fc.weight']
            if w.shape[0] == 10:
                has_fc_10 = True
        msg = [f"檔案: {os.path.basename(path)}", "目標模型: ResNet18(CIFAR10)\n分類頭: fc->10"]
        if ok:
            msg.append("載入：成功（strict=False）")
        else:
            msg.append(f"載入：失敗（{err}）")
        msg.append(f"缺失鍵: {missing[:6]}{'...' if len(missing)>6 else ''}")
        msg.append(f"多餘鍵: {unexpected[:6]}{'...' if len(unexpected)>6 else ''}")
        if has_fc_10:
            msg.append("檢測到 fc(10) 權重：與 CIFAR10 更匹配")
        return " \n".join(msg)

    else:
        # Default: try both models to offer hints
        hints = []
        try:
            m1 = LeNet(num_classes=10)
            ok1, err1, _ = try_load(m1, sd)
            hints.append(f"LeNet(三層): {'OK' if ok1 else 'Fail'}")
            if not ok1:
                hints.append(f"原因: {err1}")
        except Exception as e:
            hints.append(f"LeNet 建構失敗: {e}")
        if tv_resnet18 is not None:
            try:
                m2 = build_resnet18_cifar10()
                ok2, err2, _ = try_load(m2, sd)
                hints.append(f"ResNet18(10): {'OK' if ok2 else 'Fail'}")
                if not ok2:
                    hints.append(f"原因: {err2}")
            except Exception as e:
                hints.append(f"ResNet18 建構失敗: {e}")
        return f"檔案: {os.path.basename(path)}\n無法判斷模型類型，嘗試匹配：\n" + "\n".join(hints)


def main():
    weights_dir = os.path.join(REPO_ROOT, 'weights')
    if not os.path.isdir(weights_dir):
        print('[ERROR] 找不到 weights 目錄:', weights_dir)
        return
    files = [
        os.path.join(weights_dir, f)
        for f in os.listdir(weights_dir)
        if f.endswith(('.pt', '.pth'))
    ]
    if not files:
        print('[INFO] weights 目錄中沒有可檢查的 .pt/.pth 檔案')
        return
    print('=== 權重檔案檢查報告（亦已寫入 weights/check_report.txt）===')
    report_path = os.path.join(weights_dir, 'check_report.txt')
    lines = []
    for p in sorted(files):
        result = check_file(p)
        print(result)
        print('------------------------------')
        lines.append(result)
        lines.append('------------------------------')
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        print('報告已保存：', report_path)
    except Exception as e:
        print('寫入報告失敗：', e)


if __name__ == '__main__':
    main()