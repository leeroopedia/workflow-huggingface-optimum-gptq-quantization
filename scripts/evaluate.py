#!/usr/bin/env python3
"""
Evaluate a quantized model's perplexity.

Measures language modeling quality on the wikitext-2 test set to verify
that quantization preserves acceptable model performance.

Usage:
    python scripts/evaluate.py --model ./quantized_model
    python scripts/evaluate.py --model TheBloke/Llama-2-7B-GPTQ --seqlen 1024
    python scripts/evaluate.py --help
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logging_setup import setup_logging
from src.quantization.loader import load_quantized_model
from src.evaluation.perplexity import evaluate_perplexity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate perplexity of a GPTQ-quantized language model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate a locally quantized model:
  python scripts/evaluate.py --model ./quantized_model

  # Evaluate a model from the HuggingFace Hub:
  python scripts/evaluate.py --model TheBloke/Llama-2-7B-GPTQ

  # Use a longer sequence length:
  python scripts/evaluate.py --model ./quantized_model --seqlen 1024
        """,
    )

    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to the quantized model or HuggingFace model ID.",
    )
    parser.add_argument(
        "--seqlen", type=int, default=512,
        help="Sequence length for evaluation (default: 512).",
    )
    parser.add_argument(
        "--max-samples", type=int, default=0,
        help="Maximum number of evaluation samples (0 = all, default: 0).",
    )
    parser.add_argument(
        "--device-map", type=str, default="auto",
        help="Device mapping strategy (default: auto).",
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

    logger.info("=" * 60)
    logger.info("GPTQ Model Evaluation")
    logger.info("=" * 60)
    logger.info("Model: %s", args.model)
    logger.info("Sequence length: %d", args.seqlen)
    logger.info("=" * 60)

    model, tokenizer = load_quantized_model(
        model_name_or_path=args.model,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )

    ppl = evaluate_perplexity(
        model=model,
        tokenizer=tokenizer,
        seqlen=args.seqlen,
        max_samples=args.max_samples,
    )

    logger.info("=" * 60)
    logger.info("Perplexity: %.4f", ppl)
    logger.info("=" * 60)

    return ppl


if __name__ == "__main__":
    main()
