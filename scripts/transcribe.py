#!/usr/bin/env python
"""Transcribe a page image with the Cakradana OCR adapter.

    python scripts/transcribe.py page.jpg

Also the loader used by `eval_cer.py`, so both paths build the model and the
generation call exactly once.

`no_repeat_ngram_size` is not optional. Without it the model runs away on
dense form pages: one page in an early baseline run produced 19x the reference
length and scored CER 18.9, which inflates any mean it lands in.
"""
import argparse
import pathlib
import sys

import unsloth  # noqa: F401  # must precede torch/transformers

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE = "unsloth/DeepSeek-OCR"
ADAPTER = str(ROOT)


def check_environment():
    """Fail on a transformers that would load this model on random weights.

    transformers 5.x renamed DeepseekV2MoE -> DeepseekV2Moe *and* fused the
    experts into `experts.gate_up_proj` / `experts.down_proj`, six tensors per
    block, while the published checkpoint stores them per-expert across 11 MoE
    layers. Under 5.x none of those tensors match, so they are randomly
    initialised -- and the model still loads, still runs, and is wrong.

    This is the same import the model's remote code performs, so if it fails
    here it was going to fail there.
    """
    import transformers
    try:
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import (  # noqa: F401
            DeepseekV2MoE,
        )
    except ImportError:
        raise SystemExit(
            f"transformers {transformers.__version__} does not export "
            "DeepseekV2MoE, which DeepSeek-OCR's remote code imports. "
            "Install transformers==4.57.3."
        )


def check_experts_bound(model):
    """A fused expert layout means the checkpoint did not bind. Refuse to run."""
    fused = [n for n, _ in model.named_parameters()
             if ".experts." in n and "gate_up_proj" in n]
    if fused:
        raise SystemExit(
            f"{len(fused)} fused expert tensors found (e.g. {fused[0]}). The "
            "checkpoint stores experts per-expert, so these are randomly "
            "initialised. Install transformers==4.57.3."
        )


def load(base=BASE, adapter=ADAPTER):
    """-> (model, tokenizer, collator), ready for `transcribe`."""
    check_environment()
    from unsloth import FastVisionModel

    # sdpa, not flash_attention_2: Ampere is necessary for flash-attn 2 but not
    # sufficient, and stock Colab ships xformers rather than flash_attn, so the
    # capability check alone raises ImportError inside from_pretrained. Detect
    # it by importing it. sdpa costs throughput, not correctness.
    model, tok = FastVisionModel.from_pretrained(
        base, load_in_4bit=True, use_gradient_checkpointing="unsloth",
        trust_remote_code=True, attn_implementation="sdpa")
    check_experts_bound(model)
    if adapter:
        model.load_adapter(adapter)

    from ds_collator import DeepseekOCRCollator, remote_module

    # The remote modeling code prints a banner on every forward pass; left
    # alone it buries real errors under tens of thousands of lines.
    remote_module().print = lambda *a, **k: None
    collator = DeepseekOCRCollator(tok, max_len=4096)
    FastVisionModel.for_inference(model)
    return model, tok, collator


def transcribe(model, tok, collator, image, max_new_tokens=4096,
               no_repeat_ngram=20):
    """PIL image -> page text.

    The collator encodes with an empty target, so everything it marks -100 is
    the prompt: slicing there gives the prompt without the answer.
    """
    import torch

    encoded = collator.encode(image, "")
    prompt_len = int((encoded["labels"] == -100).sum())
    ids = encoded["input_ids"][:prompt_len].unsqueeze(0).cuda()
    mask = encoded["images_seq_mask"][:prompt_len].unsqueeze(0).cuda()
    crop, ori = encoded["images"]
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        out = model.generate(
            ids,
            images=[(crop.cuda().to(torch.bfloat16),
                     ori.cuda().to(torch.bfloat16))],
            images_seq_mask=mask,
            images_spatial_crop=encoded["images_spatial_crop"].unsqueeze(0),
            max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
            no_repeat_ngram_size=no_repeat_ngram,
            eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", help="page image; any format PIL opens")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", default=ADAPTER,
                    help="pass an empty string to run the base model")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--no-repeat-ngram", type=int, default=20)
    args = ap.parse_args()

    from PIL import Image

    model, tok, collator = load(args.base, args.adapter)
    image = Image.open(args.image).convert("RGB")
    print(transcribe(model, tok, collator, image,
                     max_new_tokens=args.max_new_tokens,
                     no_repeat_ngram=args.no_repeat_ngram))


if __name__ == "__main__":
    main()
