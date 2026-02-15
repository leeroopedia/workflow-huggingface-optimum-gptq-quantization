"""
Core GPTQ quantization logic.

Orchestrates the 7-step GPTQ quantization pipeline:
1. Quantizer configuration
2. Calibration data preparation
3. Model conversion (layer replacement)
4. First block input capture
5. Sequential block quantization
6. Weight packing
7. Post-initialization and validation

Uses Hugging Face Optimum's GPTQQuantizer under the hood.
"""

import logging
import os
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def run_quantization(
    model_name_or_path: str,
    bits: int = 4,
    group_size: int = 128,
    damp_percent: float = 0.1,
    desc_act: bool = False,
    act_group_aware: bool = True,
    sym: bool = True,
    true_sequential: bool = True,
    dataset: str = "wikitext2",
    batch_size: int = 1,
    model_seqlen: Optional[int] = None,
    format: str = "gptq",
    backend: Optional[str] = None,
    save_dir: Optional[str] = None,
    max_shard_size: str = "10GB",
    safe_serialization: bool = True,
    trust_remote_code: bool = False,
    revision: Optional[str] = None,
) -> Any:
    """Run the full GPTQ quantization pipeline on a model.

    This function loads a pretrained model, applies GPTQ quantization using
    calibration data, and optionally saves the quantized model to disk.

    Args:
        model_name_or_path: HuggingFace model ID or path to a local model.
        bits: Quantization bit width (2, 3, 4, or 8).
        group_size: Quantization group size. 128 recommended, -1 for per-column.
        damp_percent: Hessian diagonal dampening percentage.
        desc_act: Enable activation ordering for improved quality.
        act_group_aware: Group-aware activation reordering (when desc_act=False).
        sym: Use symmetric quantization.
        true_sequential: Quantize layers sequentially within each block.
        dataset: Calibration dataset name or list of text strings.
        batch_size: Calibration data batch size.
        model_seqlen: Override for model's maximum sequence length.
        format: Weight format ("gptq" or "gptq_v2").
        backend: GPTQ kernel backend (None for auto-detection).
        save_dir: Directory to save the quantized model (None to skip saving).
        max_shard_size: Maximum checkpoint shard size.
        safe_serialization: Use safetensors format when saving.
        trust_remote_code: Trust remote code from HuggingFace Hub.
        revision: Model revision (branch, tag, or commit hash).

    Returns:
        The quantized model (nn.Module).
    """
    from optimum.gptq import GPTQQuantizer

    # Step 1: Configure the quantizer
    logger.info("Step 1/7: Configuring GPTQ quantizer (bits=%d, group_size=%d)", bits, group_size)
    quantizer = GPTQQuantizer(
        bits=bits,
        dataset=dataset,
        group_size=group_size,
        damp_percent=damp_percent,
        desc_act=desc_act,
        act_group_aware=act_group_aware,
        sym=sym,
        true_sequential=true_sequential,
        model_seqlen=model_seqlen,
        batch_size=batch_size,
        format=format,
        backend=backend,
    )
    logger.info("Quantizer configured: %s", quantizer.to_dict())

    # Load model and tokenizer
    logger.info("Loading model: %s", model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        revision=revision,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.float16,
        trust_remote_code=trust_remote_code,
        revision=revision,
    )
    logger.info(
        "Model loaded: %s (%.2f M parameters)",
        model.config.model_type,
        sum(p.numel() for p in model.parameters()) / 1e6,
    )

    # Steps 2-7: Run quantization (handled internally by GPTQQuantizer)
    logger.info("Step 2/7: Preparing calibration data...")
    logger.info("Step 3/7: Converting model layers...")
    logger.info("Step 4/7: Capturing first block inputs...")
    logger.info("Step 5/7: Running sequential block quantization...")
    logger.info("Step 6/7: Packing quantized weights...")
    logger.info("Step 7/7: Post-initialization and validation...")

    quantized_model = quantizer.quantize_model(model, tokenizer)
    logger.info("Quantization complete!")

    # Save if requested
    if save_dir is not None:
        logger.info("Saving quantized model to: %s", save_dir)
        os.makedirs(save_dir, exist_ok=True)
        quantizer.save(quantized_model, save_dir, max_shard_size=max_shard_size, safe_serialization=safe_serialization)
        tokenizer.save_pretrained(save_dir)
        logger.info("Model and tokenizer saved to: %s", save_dir)

    return quantized_model
