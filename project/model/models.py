import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 28->14
        x = self.pool(F.relu(self.conv2(x)))  # 14->7
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class SimpleCifarCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 32->16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 16->8
        x = F.relu(self.bn2(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class IrisLogReg(nn.Module):
    def __init__(self, in_features: int = 4, num_classes: int = 3):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.fc(x)

def _build_resnet18(num_classes: int) -> nn.Module:
    try:
        import torchvision.models as tvm

        m = tvm.resnet18(weights=None)
        # Replace the final classifier for our num_classes
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    except Exception:
        # 優雅降級：若 torchvision 不可用，使用簡易 CNN
        return SimpleCifarCNN(num_classes=num_classes)


def build_model(model_name: str, dataset: str, num_classes: int) -> nn.Module:
    name = (model_name or "").lower()
    ds = dataset.lower()
    if name == "lenet" or (not name and ds == "mnist"):
        return LeNet(num_classes=num_classes)
    if name == "logreg" or (not name and ds == "iris"):
        return IrisLogReg(in_features=4, num_classes=num_classes)
    if name == "resnet18" or (not name and ds == "cifar10"):
        return _build_resnet18(num_classes=num_classes)
    # 未知模型名時根據數據集猜測
    if ds == "mnist":
        return LeNet(num_classes=num_classes)
    if ds == "cifar10":
        return _build_resnet18(num_classes=num_classes)
    if ds == "iris":
        return IrisLogReg(in_features=4, num_classes=num_classes)
    raise ValueError(f"Unsupported model/dataset: {model_name}/{dataset}")