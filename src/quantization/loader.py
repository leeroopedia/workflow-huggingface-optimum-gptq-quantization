"""
Load a previously quantized GPTQ model for inference.

Supports loading models quantized with this workflow or any GPTQ-compatible
model from the HuggingFace Hub.
"""

import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def load_quantized_model(
    model_name_or_path: str,
    device_map: str = "auto",
    trust_remote_code: bool = False,
    revision: Optional[str] = None,
):
    """Load a GPTQ-quantized model for inference.

    This function loads a model that was previously quantized with GPTQ,
    either from a local directory or from the HuggingFace Hub.

    Args:
        model_name_or_path: Path to the quantized model or HuggingFace model ID.
        device_map: Device mapping strategy ("auto", "cpu", or specific device).
        trust_remote_code: Trust remote code from HuggingFace Hub.
        revision: Model revision (branch, tag, or commit hash).

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info("Loading quantized model: %s", model_name_or_path)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        revision=revision,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        revision=revision,
    )

    logger.info("Quantized model loaded on device_map='%s'", device_map)
    return model, tokenizer
