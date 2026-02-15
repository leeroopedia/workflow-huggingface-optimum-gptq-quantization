# GPTQ Quantization for Large Language Models

> Reduce the memory footprint of large language models by 2-4x using GPTQ post-training quantization, powered by Hugging Face Optimum.

## Overview

### What is this?

This workflow applies [GPTQ](https://arxiv.org/abs/2210.17323) (post-training quantization) to large language models, compressing model weights from 16-bit floating point down to 2-8 bit integers. It uses calibration data to minimize quality loss through Hessian-based optimization, producing models that are significantly smaller while retaining most of their original accuracy.

### Why use this?

Deploying large language models (7B+ parameters) is expensive. A 7B-parameter model in FP16 requires ~14 GB of VRAM just for weights. GPTQ quantization to 4-bit reduces this to ~3.5 GB, enabling:

- Running large models on consumer GPUs (RTX 3090, RTX 4090)
- Serving more concurrent users with the same hardware
- Reducing cloud inference costs proportionally to compression ratio

Without quantization, you would need to either use smaller (weaker) models, pay for significantly more GPU memory, or resort to CPU inference with unacceptable latency.

### When to use this?

Use this workflow when you need to deploy a pretrained language model with reduced memory requirements and are willing to accept a small quality trade-off (typically <1% perplexity increase at 4-bit).

**Example use cases:**
- Compressing a 7B model to fit on a single consumer GPU
- Reducing serving costs for production LLM deployments
- Creating quantized model variants for distribution on the HuggingFace Hub
- Benchmarking quantization quality across different bit widths and configurations

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended) or Intel CPU with IPEX support
- ~2x the model size in system RAM during quantization

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-optimum-gptq-quantization.git
cd workflow-huggingface-optimum-gptq-quantization
pip install -r requirements.txt
```

### Basic Usage

```bash
# Quantize OPT-125M to 4-bit (small model, good for testing)
python scripts/quantize.py \
    --model facebook/opt-125m \
    --bits 4 \
    --dataset wikitext2 \
    --save-dir ./quantized_model

# Or use the config file
python scripts/quantize.py --config config/default.yaml
```

### Verify the quantized model

```bash
# Run inference with the quantized model
python scripts/inference.py \
    --model ./quantized_model \
    --prompt "The meaning of life is"

# Evaluate perplexity
python scripts/evaluate.py --model ./quantized_model
```

---

## Project Structure

```
workflow-huggingface-optimum-gptq-quantization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default quantization configuration
├── src/
│   ├── __init__.py
│   ├── quantization/
│   │   ├── __init__.py
│   │   ├── quantizer.py          # Core quantization pipeline (7-step workflow)
│   │   └── loader.py             # Load quantized models for inference
│   ├── data/
│   │   ├── __init__.py
│   │   └── calibration.py        # Calibration dataset loading and preparation
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── perplexity.py         # Perplexity evaluation for quality measurement
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML configuration loader and validator
│       └── logging_setup.py      # Logging configuration
└── scripts/
    ├── quantize.py               # Main entry point: run quantization
    ├── evaluate.py               # Evaluate quantized model perplexity
    └── inference.py              # Generate text with a quantized model
```

**Why this structure?** GPTQ quantization is a multi-stage ML optimization pipeline with distinct concerns: data preparation, the quantization algorithm itself, and post-quantization evaluation. The `src/` layout separates these responsibilities so each can be understood, tested, and modified independently. Scripts in `scripts/` provide CLI entry points that compose the library modules.

---

## Configuration

Configuration can be provided via YAML file (`config/default.yaml`) or CLI arguments. CLI arguments override config file values.

### Key Parameters

| Parameter | Description | Default | Valid Values |
|-----------|-------------|---------|--------------|
| `bits` | Quantization bit width | `4` | 2, 3, 4, 8 |
| `group_size` | Quantization group size | `128` | -1 (per-column), or any positive integer |
| `damp_percent` | Hessian dampening | `0.1` | 0 < x < 1 |
| `desc_act` | Activation ordering | `false` | true/false |
| `sym` | Symmetric quantization | `true` | true/false |
| `dataset` | Calibration dataset | `"wikitext2"` | "wikitext2", "c4", "c4-new" |
| `format` | Weight format | `"gptq"` | "gptq", "gptq_v2" |

### Configuration Guidance

- **4-bit, group_size=128** is the most common setting, offering a good balance of compression and quality
- **desc_act=true** (activation ordering) improves quantization quality but slows inference on some backends
- **act_group_aware=true** provides quality improvements when desc_act is disabled
- **group_size=-1** enables per-column quantization (smaller model, potentially lower quality)
- **8-bit** quantization preserves nearly all quality but provides less compression

---

## Detailed Usage

### Step-by-Step Guide

The GPTQ quantization workflow follows 7 sequential steps:

1. **Quantizer Configuration** — Initialize the quantizer with bit width, group size, and other hyperparameters. Parameters are validated (e.g., bits must be 2/3/4/8, damp_percent in (0,1)).

2. **Calibration Data Preparation** — Load and tokenize calibration data (128 samples by default). Standard datasets like wikitext2 or c4 are downloaded from the HuggingFace Hub. Custom text can also be provided.

3. **Model Conversion** — Identify transformer blocks (auto-detected via naming patterns like `model.layers`) and replace `nn.Linear` layers with quantization-aware `QuantLinear` placeholders.

4. **First Block Input Capture** — Run calibration data through the model's embedding layers, capturing the hidden states at the input to the first transformer block using a forward pre-hook.

5. **Sequential Block Quantization** — For each transformer block, accumulate Hessian statistics (H += input^T * input) via forward hooks, then solve for optimal quantized weights using the GPTQ algorithm (`fasterquant`). Outputs from each quantized block feed into the next.

6. **Weight Packing** — Convert quantized weights into the compact integer format expected by the inference backend (ExLlama, Marlin, Triton).

7. **Post-initialization** — Apply format conversions, initialize backend-specific buffers, and configure the model for inference.

### Advanced Options

```bash
# Quantize with activation ordering for best quality
python scripts/quantize.py \
    --model meta-llama/Llama-2-7b-hf \
    --bits 4 \
    --desc-act \
    --save-dir ./llama2-4bit-actorder

# 3-bit quantization for maximum compression
python scripts/quantize.py \
    --model facebook/opt-1.3b \
    --bits 3 \
    --group-size 128 \
    --save-dir ./opt-1.3b-3bit

# Asymmetric quantization (requires gptqmodel)
python scripts/quantize.py \
    --model facebook/opt-350m \
    --bits 4 \
    --no-sym \
    --save-dir ./opt-350m-4bit-asym

# Custom calibration dataset
python scripts/quantize.py \
    --model facebook/opt-125m \
    --bits 4 \
    --dataset c4 \
    --save-dir ./opt-125m-c4-calibrated
```

### Using the Library Programmatically

```python
from src.quantization import run_quantization, load_quantized_model
from src.evaluation import evaluate_perplexity

# Quantize a model
model = run_quantization(
    model_name_or_path="facebook/opt-125m",
    bits=4,
    group_size=128,
    dataset="wikitext2",
    save_dir="./quantized_model",
)

# Load and evaluate
model, tokenizer = load_quantized_model("./quantized_model")
ppl = evaluate_perplexity(model, tokenizer)
print(f"Perplexity: {ppl:.4f}")
```

---

## References

- [GPTQ Paper: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [Hugging Face Optimum](https://github.com/huggingface/optimum) — Source implementation
- [GPTQModel](https://github.com/ModelCloud/GPTQModel) — GPTQ kernel backend
- [Hugging Face Optimum GPTQ Documentation](https://huggingface.co/docs/optimum/en/llm_quantization/usage_guides/quantization)

---

## License

This project follows the same license as the source implementation.
See the [Hugging Face Optimum repository](https://github.com/huggingface/optimum) (Apache License 2.0).
