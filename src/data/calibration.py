"""
Calibration data loading and preparation for GPTQ quantization.

Supports standard datasets from the GPTQ paper (wikitext2, c4, c4-new)
as well as custom text data provided as a list of strings.
"""

import logging
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def load_calibration_data(
    dataset: Union[str, List[str]],
    tokenizer: Any,
    nsamples: int = 128,
    seqlen: int = 2048,
    seed: int = 0,
    batch_size: int = 1,
    pad_token_id: Optional[int] = None,
) -> List[Dict[str, torch.LongTensor]]:
    """Load and prepare calibration data for GPTQ quantization.

    This function handles three input modes:
    1. A dataset name string (e.g., "wikitext2", "c4", "c4-new")
    2. A list of raw text strings to tokenize
    3. A list of pre-tokenized dictionaries with "input_ids" and "attention_mask"

    Args:
        dataset: Dataset name, list of strings, or pre-tokenized data.
        tokenizer: HuggingFace tokenizer instance or model ID string.
        nsamples: Number of calibration samples to generate.
        seqlen: Sequence length for each sample.
        seed: Random seed for reproducibility.
        batch_size: Batch size for the output data.
        pad_token_id: Pad token ID (required if batch_size > 1).

    Returns:
        List of batched dictionaries with "input_ids" and "attention_mask" tensors.

    Raises:
        ValueError: If dataset format is invalid or required packages are missing.
    """
    from optimum.gptq.data import get_dataset, prepare_dataset

    if isinstance(tokenizer, str):
        logger.info("Loading tokenizer from: %s", tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)

    # Handle pre-tokenized data
    if isinstance(dataset, list) and len(dataset) > 0 and isinstance(dataset[0], dict):
        logger.info("Using pre-tokenized calibration data (%d samples)", len(dataset))
        raw_data = dataset
    elif isinstance(dataset, str):
        logger.info(
            "Loading calibration dataset '%s' (nsamples=%d, seqlen=%d, seed=%d)",
            dataset, nsamples, seqlen, seed,
        )
        raw_data = get_dataset(
            dataset_name=dataset,
            tokenizer=tokenizer,
            nsamples=nsamples,
            seqlen=seqlen,
            seed=seed,
            split="train",
        )
    elif isinstance(dataset, list):
        logger.info("Tokenizing %d custom text samples", len(dataset))
        raw_data = [tokenizer(text, return_tensors="pt") for text in dataset]
    else:
        raise ValueError(
            f"dataset must be a string, list of strings, or list of dicts. Got: {type(dataset)}"
        )

    prepared = prepare_dataset(
        raw_data,
        batch_size=batch_size,
        pad_token_id=pad_token_id,
    )
    logger.info("Prepared %d calibration batches (batch_size=%d)", len(prepared), batch_size)
    return prepared
