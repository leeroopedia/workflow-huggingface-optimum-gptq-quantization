#!/usr/bin/env python3
"""
Quantize a language model using GPTQ.

This is the main entry point for the GPTQ quantization workflow. It loads
a pretrained model, applies post-training quantization using calibration data,
and saves the compressed model.

Usage:
    # Using a config file:
    python scripts/quantize.py --config config/default.yaml

    # Using command-line arguments:
    python scripts/quantize.py \
        --model facebook/opt-125m \
        --bits 4 \
        --group-size 128 \
        --dataset wikitext2 \
        --save-dir ./quantized_model

    # See all options:
    python scripts/quantize.py --help
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, get_quantizer_kwargs
from src.utils.logging_setup import setup_logging
from src.quantization.quantizer import run_quantization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize a language model using GPTQ post-training quantization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quantize OPT-125M to 4-bit with default settings:
  python scripts/quantize.py --model facebook/opt-125m --save-dir ./quantized_model

  # Quantize with activation ordering for better quality:
  python scripts/quantize.py --model meta-llama/Llama-2-7b-hf --bits 4 --desc-act --save-dir ./llama2-4bit

  # Use a YAML config file:
  python scripts/quantize.py --config config/default.yaml
        """,
    )

    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file. CLI args override config values.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="HuggingFace model ID or local path (e.g., 'facebook/opt-125m').",
    )
    parser.add_argument(
        "--bits", type=int, default=None, choices=[2, 3, 4, 8],
        help="Quantization bit width (default: 4).",
    )
    parser.add_argument(
        "--group-size", type=int, default=None,
        help="Quantization group size. 128 recommended, -1 for per-column (default: 128).",
    )
    parser.add_argument(
        "--damp-percent", type=float, default=None,
        help="Hessian diagonal dampening percentage (default: 0.1).",
    )
    parser.add_argument(
        "--desc-act", action="store_true", default=None,
        help="Enable activation ordering for improved quality (slower inference).",
    )
    parser.add_argument(
        "--no-sym", action="store_true", default=False,
        help="Use asymmetric quantization (default: symmetric).",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Calibration dataset: 'wikitext2', 'c4', 'c4-new' (default: wikitext2).",
    )
    parser.add_argument(
        "--nsamples", type=int, default=128,
        help="Number of calibration samples (default: 128).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Calibration batch size (default: 1).",
    )
    parser.add_argument(
        "--model-seqlen", type=int, default=None,
        help="Override model's max sequence length.",
    )
    parser.add_argument(
        "--format", type=str, default=None, choices=["gptq", "gptq_v2"],
        help="Weight format (default: gptq).",
    )
    parser.add_argument(
        "--backend", type=str, default=None,
        help="GPTQ kernel backend (default: auto-detect).",
    )
    parser.add_argument(
        "--save-dir", type=str, default=None,
        help="Directory to save the quantized model.",
    )
    parser.add_argument(
        "--trust-remote-code", action="store_true", default=False,
        help="Trust remote code from HuggingFace Hub.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO).",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    logger = setup_logging(args.log_level)

    # Load config file if provided
    config = {}
    if args.config:
        logger.info("Loading configuration from: %s", args.config)
        config = load_config(args.config)

    # Resolve model name (CLI overrides config)
    model_name = args.model or config.get("model", {}).get("name_or_path")
    if not model_name:
        logger.error("No model specified. Use --model or set model.name_or_path in config.")
        sys.exit(1)

    # Build quantization kwargs from config, then override with CLI args
    if args.config:
        quant_kwargs = get_quantizer_kwargs(config)
    else:
        quant_kwargs = {}

    # CLI overrides
    if args.bits is not None:
        quant_kwargs["bits"] = args.bits
    if args.group_size is not None:
        quant_kwargs["group_size"] = args.group_size
    if args.damp_percent is not None:
        quant_kwargs["damp_percent"] = args.damp_percent
    if args.desc_act is not None:
        quant_kwargs["desc_act"] = args.desc_act
    if args.no_sym:
        quant_kwargs["sym"] = False
    if args.dataset is not None:
        quant_kwargs["dataset"] = args.dataset
    if args.batch_size is not None:
        quant_kwargs["batch_size"] = args.batch_size
    if args.model_seqlen is not None:
        quant_kwargs["model_seqlen"] = args.model_seqlen
    if args.format is not None:
        quant_kwargs["format"] = args.format
    if args.backend is not None:
        quant_kwargs["backend"] = args.backend

    # Set defaults for values not provided
    quant_kwargs.setdefault("bits", 4)
    quant_kwargs.setdefault("group_size", 128)
    quant_kwargs.setdefault("damp_percent", 0.1)
    quant_kwargs.setdefault("desc_act", False)
    quant_kwargs.setdefault("sym", True)
    quant_kwargs.setdefault("dataset", "wikitext2")
    quant_kwargs.setdefault("batch_size", 1)

    # Resolve save directory
    save_dir = args.save_dir or config.get("output", {}).get("save_dir")
    max_shard_size = config.get("output", {}).get("max_shard_size", "10GB")
    safe_serialization = config.get("output", {}).get("safe_serialization", True)
    trust_remote_code = args.trust_remote_code or config.get("model", {}).get("trust_remote_code", False)
    revision = config.get("model", {}).get("revision")

    logger.info("=" * 60)
    logger.info("GPTQ Quantization")
    logger.info("=" * 60)
    logger.info("Model: %s", model_name)
    logger.info("Bits: %d", quant_kwargs["bits"])
    logger.info("Group size: %d", quant_kwargs["group_size"])
    logger.info("Dataset: %s", quant_kwargs["dataset"])
    logger.info("Save directory: %s", save_dir or "(not saving)")
    logger.info("=" * 60)

    quantized_model = run_quantization(
        model_name_or_path=model_name,
        save_dir=save_dir,
        max_shard_size=max_shard_size,
        safe_serialization=safe_serialization,
        trust_remote_code=trust_remote_code,
        revision=revision,
        **quant_kwargs,
    )

    logger.info("Quantization pipeline completed successfully!")
    return quantized_model


if __name__ == "__main__":
    main()
