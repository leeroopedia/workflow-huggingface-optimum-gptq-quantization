#!/usr/bin/env python3
"""
Run inference with a GPTQ-quantized model.

Loads a quantized model and generates text from a prompt, demonstrating
that the quantized model produces coherent output.

Usage:
    python scripts/inference.py --model ./quantized_model --prompt "The meaning of life is"
    python scripts/inference.py --model TheBloke/Llama-2-7B-GPTQ --prompt "Hello, world"
    python scripts/inference.py --help
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logging_setup import setup_logging
from src.quantization.loader import load_quantized_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate text using a GPTQ-quantized language model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate from a local quantized model:
  python scripts/inference.py --model ./quantized_model --prompt "Once upon a time"

  # Generate from a Hub model with custom parameters:
  python scripts/inference.py \\
      --model TheBloke/Llama-2-7B-GPTQ \\
      --prompt "The quick brown fox" \\
      --max-new-tokens 200 \\
      --temperature 0.7
        """,
    )

    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to the quantized model or HuggingFace model ID.",
    )
    parser.add_argument(
        "--prompt", type=str, default="The meaning of life is",
        help="Input prompt for text generation.",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=128,
        help="Maximum number of tokens to generate (default: 128).",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--top-p", type=float, default=0.9,
        help="Nucleus sampling top-p (default: 0.9).",
    )
    parser.add_argument(
        "--do-sample", action="store_true", default=True,
        help="Use sampling for generation (default: True).",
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

    logger.info("Loading quantized model: %s", args.model)
    model, tokenizer = load_quantized_model(
        model_name_or_path=args.model,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )

    logger.info("Generating text...")
    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
    )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\n" + "=" * 60)
    print("Prompt:", args.prompt)
    print("-" * 60)
    print("Generated:", generated_text)
    print("=" * 60 + "\n")

    return generated_text


if __name__ == "__main__":
    main()
