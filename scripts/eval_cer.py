#!/usr/bin/env python
"""Reproduce this adapter's CER against the public dataset.

    python scripts/eval_cer.py --buckets eval_scan            # the tuned model
    python scripts/eval_cer.py --buckets eval_scan --adapter ''   # the baseline

Two numbers that mean different things:

  eval_scan  : image-only pages from held-out hosts, scored against
               teacher_labels -- itself a model's reading of a scan. This is
               the honest number, and the one the model card headlines.
  eval_clean : the reference is `pdftotext -layout` output, which this adapter
               was trained to reproduce. A low CER here measures agreement
               with an extractor, not accuracy. Do not quote it as accuracy.

The published figures were measured against the PRIVATE pre-redaction corpus
on 40 clean and 25 scan pages. This script reads the public release, which is
a redacted subset, so it selects different pages and will not reproduce those
numbers to the digit. It reproduces the comparison: run it twice, once with
--adapter '' for the baseline, and read the difference.
"""
import argparse
import gzip
import json
import pathlib
import re
import statistics
import sys

import unsloth  # noqa: F401  # must precede torch/transformers

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from transcribe import ADAPTER, BASE, load, transcribe  # noqa: E402

REPO = "cakradana-app/cakradana-kpu-filings-14k-pages"

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--repo", default=REPO)
ap.add_argument("--base", default=BASE)
ap.add_argument("--adapter", default=ADAPTER,
                help="pass an empty string for the baseline")
ap.add_argument("--pages", type=int, default=25)
ap.add_argument("--max-new-tokens", type=int, default=4096)
ap.add_argument("--no-repeat-ngram", type=int, default=20)
ap.add_argument("--buckets", default="eval_scan",
                help="comma separated: eval_scan,eval_clean")
ap.add_argument("--out", default="eval_cer.json")
args = ap.parse_args()

from datasets import load_dataset  # noqa: E402

model, tok, collator = load(args.base, args.adapter)

_WS = re.compile(r"\s+")


def norm(text):
    return _WS.sub(" ", text).strip()


def cer(reference, hypothesis):
    if not reference:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        current = [i]
        for j, h in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(reference)


def score(pairs, label):
    raw, normed, ratios = [], [], []
    for i, (image, truth) in enumerate(pairs):
        hypothesis = transcribe(model, tok, collator, image,
                                max_new_tokens=args.max_new_tokens,
                                no_repeat_ngram=args.no_repeat_ngram)
        raw.append(cer(truth, hypothesis))
        normed.append(cer(norm(truth), norm(hypothesis)))
        # Ratio on NORMALISED text. Measured against the raw label it is
        # meaningless: 29% of `pdftotext -layout` characters are column
        # padding, so a perfect clean-text transcription scores ~0.70 and
        # trips a naive truncation threshold on almost every page.
        ratio = len(norm(hypothesis)) / max(len(norm(truth)), 1)
        ratios.append(ratio)
        flag = "  RUNAWAY" if ratio > 1.5 else ("  TRUNCATED?" if ratio < 0.6 else "")
        print(f"  [{label} {i+1}/{len(pairs)}] raw {raw[-1]:.4f} "
              f"norm {normed[-1]:.4f} len_ratio {ratio:.2f}{flag}", flush=True)
    wellformed = [s for s, r in zip(normed, ratios) if 0.6 <= r <= 1.5]
    return {
        "n": len(pairs),
        "cer_raw_mean": sum(raw) / len(raw) if raw else None,
        "cer_norm_mean": sum(normed) / len(normed) if normed else None,
        "cer_norm_median": statistics.median(normed) if normed else None,
        "cer_norm_mean_wellformed_only":
            (sum(wellformed) / len(wellformed)) if wellformed else None,
        "n_wellformed": len(wellformed),
        "n_runaway": sum(1 for r in ratios if r > 1.5),
        "n_truncated": sum(1 for r in ratios if r < 0.6),
    }


results = {"base": args.base, "adapter": args.adapter or None, "repo": args.repo}
buckets = [b.strip() for b in args.buckets.split(",") if b.strip()]
shards = load_dataset(args.repo, "ocr") if buckets else None

if "eval_clean" in buckets:
    seen, pairs = set(), []
    for row in shards["eval_clean"]:
        if row["__key__"] in seen or not row["txt"].strip():
            continue
        seen.add(row["__key__"])
        pairs.append((row["jpg"].convert("RGB"), row["txt"]))
        if len(pairs) >= args.pages:
            break
    results["eval_clean"] = score(pairs, "clean")

if "eval_scan" in buckets:
    # Read the JSONL directly rather than through load_dataset. Its `records`
    # column is a list of structs whose fields are sparse by design -- a record
    # carries only what survived span validation -- so Arrow cannot infer one
    # schema across chunks and raises DatasetGenerationCastError. Only three
    # string fields are needed here, so the typed loader buys nothing.
    import huggingface_hub

    labels_path = huggingface_hub.hf_hub_download(
        args.repo, "data/manifests/teacher_labels.jsonl.gz", repo_type="dataset")
    truth_by_key = {}
    with gzip.open(labels_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            # `host_split` is the HOST split used for extraction training; it
            # is not the OCR bucket, since every key in this file is an
            # eval_scan page. Scoring the train side reports memorisation.
            #
            # Read the key by its exact name. The private corpus called this
            # `split`, and `row.get("split")` here returns None for every row,
            # which silently disables the filter rather than raising.
            if row["host_split"] == "train":
                continue
            transcription = (row.get("transcription") or "").strip()
            if transcription:
                truth_by_key[row["key"]] = transcription
    print(f"{len(truth_by_key)} held-out transcriptions", flush=True)

    seen, pairs = set(), []
    for row in shards["eval_scan"]:
        key = row["__key__"]
        if key in seen or key not in truth_by_key:
            continue
        seen.add(key)
        pairs.append((row["jpg"].convert("RGB"), truth_by_key[key]))
        if len(pairs) >= args.pages:
            break
    results["eval_scan"] = score(pairs, "scan")

print("\n=== RESULTS ===", flush=True)
print(json.dumps(results, indent=1), flush=True)
pathlib.Path(args.out).write_text(json.dumps(results, indent=1))
