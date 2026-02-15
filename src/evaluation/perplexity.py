"""
Perplexity evaluation for quantized models.

Measures language modeling quality on wikitext-2 to verify
that quantization has not degraded the model excessively.
"""

import logging

import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


def evaluate_perplexity(
    model: nn.Module,
    tokenizer,
    dataset_name: str = "wikitext2",
    seqlen: int = 512,
    max_samples: int = 0,
) -> float:
    """Evaluate perplexity of a (quantized) language model.

    Computes perplexity on the wikitext-2 test set using a sliding window
    approach. Lower perplexity indicates better model quality.

    Args:
        model: The language model to evaluate.
        tokenizer: The tokenizer for the model.
        dataset_name: Dataset to evaluate on (currently supports "wikitext2").
        seqlen: Sequence length for evaluation windows.
        max_samples: Maximum number of samples (0 = use all).

    Returns:
        The perplexity score as a float.
    """
    logger.info("Evaluating perplexity on %s (seqlen=%d)", dataset_name, seqlen)

    data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = tokenizer("\n\n".join(data["text"]), return_tensors="pt")
    input_ids = text.input_ids.to(model.device)

    model.eval()
    n_samples = input_ids.numel() // seqlen
    if max_samples > 0:
        n_samples = min(n_samples, max_samples)

    nlls = []

    with tqdm(range(n_samples), desc="Perplexity") as progress_bar:
        for i in progress_bar:
            start_index = i * seqlen
            end_index = (i + 1) * seqlen
            batch = input_ids[:, start_index:end_index].to(model.device)

            with torch.no_grad():
                logits = model(batch).logits

            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = input_ids[:, start_index:end_index][:, 1:]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            neg_log_likelihood = loss.float() * seqlen
            nlls.append(neg_log_likelihood)

            curr_ppl = torch.exp(torch.stack(nlls).sum() / ((i + 1) * seqlen))
            progress_bar.set_description(f"Perplexity {curr_ppl:.3f}")

    ppl = torch.exp(torch.stack(nlls).sum() / (n_samples * seqlen))
    logger.info("Final perplexity: %.4f", ppl.item())
    return ppl.item()
