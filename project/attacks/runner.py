from typing import Optional, Tuple

import torch
import torch.nn.functional as F

torchattacks = None

def _lazy_import():
    global torchattacks
    if torchattacks is None:
        try:
            import torchattacks as _ta
            torchattacks = _ta
        except Exception:
            torchattacks = None


def build_attack(name: str, model: torch.nn.Module, eps: float, steps: int = 1):
    _lazy_import()
    n = name.lower()
    if torchattacks is not None:
        if n == "fgsm":
            return torchattacks.FGSM(model, eps=eps)
        elif n == "pgd":
            return torchattacks.PGD(model, eps=eps, alpha=eps / max(steps, 1), steps=steps, random_start=False)
        else:
            raise ValueError(f"Unsupported attack: {name}")
    alpha = eps / max(steps, 1)
    if n == "fgsm":
        class FGSM:
            def __init__(self, m, e):
                self.m = m
                self.e = e
            def __call__(self, x, y):
                x = x.detach().clone()
                x.requires_grad_(True)
                logits = self.m(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                g = x.grad.detach().sign()
                adv = torch.clamp(x + self.e * g, 0.0, 1.0)
                return adv.detach()
        return FGSM(model, eps)
    elif n == "pgd":
        class PGD:
            def __init__(self, m, e, a, s):
                self.m = m
                self.e = e
                self.a = a
                self.s = s
            def __call__(self, x, y):
                x0 = x.detach().clone()
                adv = x0.clone()
                for _ in range(self.s):
                    adv.requires_grad_(True)
                    logits = self.m(adv)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    g = adv.grad.detach().sign()
                    adv = adv.detach() + self.a * g
                    adv = torch.max(torch.min(adv, x0 + self.e), x0 - self.e)
                    adv = torch.clamp(adv, 0.0, 1.0)
                return adv.detach()
        return PGD(model, eps, alpha, steps)
    else:
        raise ValueError(f"Unsupported attack: {name}")


@torch.no_grad()
def evaluate_accuracy(model: torch.nn.Module, loader, device: torch.device, max_batches: Optional[int] = None) -> float:
    model.eval()
    correct = 0
    total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def evaluate_adversarial(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    attack_name: str,
    eps: float,
    steps: int,
    max_batches: Optional[int] = None,
) -> float:
    model.eval()
    attack = build_attack(attack_name, model, eps=eps, steps=steps)
    correct = 0
    total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        adv_x = attack(x, y)
        logits = model(adv_x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)