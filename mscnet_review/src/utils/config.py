"""Configuration loading and merging utilities.

All training hyper-parameters, data paths, and model settings are stored in
YAML files and loaded into plain ``dict`` objects.  A shallow merge helper is
provided so that a task-specific config can inherit from a shared data config.
"""

from __future__ import annotations

import copy
import argparse
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return a plain dict.

    Parameters
    ----------
    path : str | Path
        Path to the YAML file.

    Returns
    -------
    dict[str, Any]
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    yaml.YAMLError
        If the file contains invalid YAML.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if cfg is None:
        cfg = {}
    return cfg


def merge_configs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into a deep copy of *base*.

    Values in *override* take precedence.  Nested dicts are merged recursively;
    non-dict values are replaced outright.

    Parameters
    ----------
    base : dict
        Base configuration (e.g. shared data config).
    override : dict
        Override configuration (e.g. task-specific training config).

    Returns
    -------
    dict
        Merged configuration.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_train_config(config_path: str | Path) -> dict[str, Any]:
    """Load a training config and automatically merge the referenced data config.

    If the training config contains a ``data_config`` key pointing to another
    YAML file, that file is loaded first and the training config is merged on
    top.

    Parameters
    ----------
    config_path : str | Path
        Path to the training YAML file.

    Returns
    -------
    dict[str, Any]
        Fully merged configuration.
    """
    train_cfg = load_config(config_path)
    data_cfg_path = train_cfg.pop("data_config", None)
    if data_cfg_path is not None:
        data_cfg = load_config(data_cfg_path)
        return merge_configs(data_cfg, train_cfg)
    return train_cfg


def parse_args_with_config() -> dict[str, Any]:
    """Minimal CLI argument parser that reads ``--config`` and optional overrides.

    Returns
    -------
    dict[str, Any]
        Merged configuration dictionary.
    """
    parser = argparse.ArgumentParser(description="Prostate MRI Completion Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Key=value overrides, e.g. training.epochs=500 seed=123",
    )
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    if args.resume:
        cfg["resume"] = args.resume

    for item in args.override:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key_str, val_str = item.split("=", 1)
        keys = key_str.split(".")
        sub = cfg
        for k in keys[:-1]:
            sub = sub.setdefault(k, {})
        sub[keys[-1]] = _auto_cast(val_str)

    return cfg


def _auto_cast(value: str) -> Any:
    """Try to cast a CLI string to int / float / bool, falling back to str."""
    if value.lower() in ("true", "yes"):
        return True
    if value.lower() in ("false", "no"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
