import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]


class Config:
    def __init__(self, data: Dict[str, Any]):
        self._data = data

    def __getattr__(self, item):
        try:
            return self._data[item]
        except KeyError:
            raise AttributeError(item)

    def __getitem__(self, item):
        return self._data[item]

    def get(self, key: str, default: Any = None):
        return self._data.get(key, default)

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data})"


def _load_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.suffix.lower() in {".yaml", ".yml"}:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    elif path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}")


def _resolve_device(value: str) -> str:
    if value == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return value


def _dataset_defaults(dataset: str) -> Dict[str, Any]:
    mapping = {
        "mnist": {"model": "lenet"},
        "cifar10": {"model": "resnet18"},
        "iris": {"model": "logreg"},
    }
    return mapping.get(dataset.lower(), {})


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config file")
    p.add_argument("--dataset", type=str, default=None, choices=["mnist", "cifar10", "iris"], help="Dataset name")
    p.add_argument("--data-dir", type=str, default=None, help="Data directory")
    p.add_argument("--output-dir", type=str, default=None, help="Output directory")
    p.add_argument("--batch-size", type=int, default=None, help="Batch size")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers")
    p.add_argument("--device", type=str, default=None, help="Device, e.g., cpu/cuda")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--model", type=str, default=None, help="Model name")
    p.add_argument("--attack", type=str, default=None, help="Attack method (fgsm/pgd/etc)")
    p.add_argument("--eps", type=float, default=None, help="Attack epsilon")
    p.add_argument("--alpha", type=float, default=None, help="Attack step size")
    p.add_argument("--steps", type=int, default=None, help="Attack steps (for PGD)")
    p.add_argument("--epochs", type=int, default=None, help="Training epochs")
    p.add_argument("--lr", type=float, default=None, help="Learning rate")
    p.add_argument("--weight-decay", type=float, default=None, help="Weight decay")
    p.add_argument("--train-max-batches", type=int, default=None, help="Max train batches for quick runs")
    p.add_argument("--test-max-batches", type=int, default=None, help="Max test batches for quick runs")
    p.add_argument("--run-name", type=str, default=None, help="Run name/tag")
    p.add_argument("--weights", type=str, default=None, help="Path to weights file (.pt/.pth)")
    p.add_argument("--skip-train", action="store_true", help="Skip training and only evaluate")
    return p


def get_config(argv: Optional[list] = None) -> Config:
    # Load default YAML
    default_path = ROOT_DIR / "config" / "default.yaml"
    cfg = _load_file(default_path)

    # Parse CLI
    args = _build_arg_parser().parse_args([] if argv is None else argv)
    cli_overrides: Dict[str, Any] = {}

    if args.config:
        user_cfg = _load_file(Path(args.config))
        cfg = _merge(cfg, user_cfg)

    # Flattened CLI overrides
    cli_overrides.update(
        {
            "dataset": args.dataset,
            "data_dir": args.data_dir,
            "output_dir": args.output_dir,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "device": args.device,
            "seed": args.seed,
            "model": args.model,
            "attack": args.attack,
            "run_name": args.run_name,
            "train_max_batches": args.train_max_batches,
            "test_max_batches": args.test_max_batches,
            "weights": args.weights,
            "skip_train": args.skip_train,
            "train": {
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            },
            "attack_params": {
                "eps": args.eps,
                "alpha": args.alpha,
                "steps": args.steps,
            },
        }
    )
    cfg = _merge(cfg, cli_overrides)

    # Resolve dataset-based defaults if model not set explicitly
    ds = str(cfg.get("dataset", "mnist")).lower()
    ds_defaults = _dataset_defaults(ds)
    cfg = _merge(ds_defaults, cfg)  # prefer explicit cfg

    # Resolve device 'auto'
    cfg["device"] = _resolve_device(str(cfg.get("device", "auto")))

    # Resolve directories to absolute paths
    data_dir = Path(cfg.get("data_dir", "data"))
    out_dir = Path(cfg.get("output_dir", "runs"))
    if not data_dir.is_absolute():
        data_dir = ROOT_DIR / data_dir
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    cfg["data_dir"] = str(data_dir)
    cfg["output_dir"] = str(out_dir)

    return Config(cfg)


__all__ = ["get_config", "Config"]