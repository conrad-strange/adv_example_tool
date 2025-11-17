# 權重目錄（weights/）

此目錄用於存放已訓練的模型權重，應用會自動嘗試載入以下檔名：

- MNIST/LeNet：`mnist_lenet.pt`、`mnist_lenet.pth`、`lenet_mnist.pt`
- CIFAR10/ResNet18：`cifar10_resnet18.pt`、`cifar10_resnet18.pth`、`resnet18_cifar10.pt`

放置方式：
- 請將檔案直接放在本目錄下（`weights/`）。
- 支援 `state_dict`（純權重字典）或包裹字典包含鍵 `state_dict` 兩種格式。
- 若鍵名不完全匹配，程式以 `strict=False` 載入，會略過不匹配的權重（建議完全匹配以保證效果）。

範例（PyTorch 保存）：

```python
# 保存
torch.save(model.state_dict(), 'weights/mnist_lenet.pt')
# 或包裹字典
torch.save({'state_dict': model.state_dict()}, 'weights/cifar10_resnet18.pt')
```

注意：
- MNIST/LeNet 預期 `num_classes=10`（對應 fc2）。
- CIFAR10/ResNet18 預期 `num_classes=10`（對應 fc）。