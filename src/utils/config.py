"""
Configuration loader for GPTQ quantization workflow.

Reads YAML configuration files and provides validated settings
for the quantization pipeline.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the parsed configuration.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required fields are missing or invalid.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    _validate_config(config)
    return config


def _validate_config(config: Dict[str, Any]) -> None:
    """Validate configuration values.

    Args:
        config: The parsed configuration dictionary.

    Raises:
        ValueError: If configuration values are invalid.
    """
    quant = config.get("quantization", {})

    bits = quant.get("bits", 4)
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"bits must be one of [2, 3, 4, 8], got {bits}")

    group_size = quant.get("group_size", 128)
    if group_size != -1 and group_size <= 0:
        raise ValueError(f"group_size must be > 0 or -1, got {group_size}")

    damp_percent = quant.get("damp_percent", 0.1)
    if not (0 < damp_percent < 1):
        raise ValueError(f"damp_percent must be between 0 and 1, got {damp_percent}")

    fmt = quant.get("format", "gptq")
    if fmt not in ("gptq", "gptq_v2"):
        raise ValueError(f"format must be 'gptq' or 'gptq_v2', got {fmt}")

    model = config.get("model", {})
    if not model.get("name_or_path"):
        raise ValueError("model.name_or_path is required")


def get_quantizer_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract GPTQQuantizer constructor arguments from config.

    Args:
        config: The full configuration dictionary.

    Returns:
        Dictionary of keyword arguments for GPTQQuantizer.__init__.
    """
    quant = config.get("quantization", {})
    calib = config.get("calibration", {})

    kwargs = {
        "bits": quant.get("bits", 4),
        "group_size": quant.get("group_size", 128),
        "damp_percent": quant.get("damp_percent", 0.1),
        "desc_act": quant.get("desc_act", False),
        "act_group_aware": quant.get("act_group_aware", True),
        "sym": quant.get("sym", True),
        "true_sequential": quant.get("true_sequential", True),
        "format": quant.get("format", "gptq"),
        "batch_size": calib.get("batch_size", 1),
        "dataset": calib.get("dataset", "wikitext2"),
    }

    if quant.get("backend") is not None:
        kwargs["backend"] = quant["backend"]

    if calib.get("max_seq_length") is not None:
        kwargs["model_seqlen"] = calib["max_seq_length"]

    return kwargs
