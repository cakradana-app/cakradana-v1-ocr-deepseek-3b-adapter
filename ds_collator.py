"""Training data path for DeepSeek-OCR.

`UnslothVisionDataCollator` cannot be used here. DeepSeek-OCR registers only
AutoConfig and AutoModel in its `auto_map`, ships no `preprocessor_config.json`
and no `processing_*.py`, so unsloth returns a plain tokenizer -- and the
collator's first line is `if not hasattr(processor, "image_processor"): raise`.
Unsloth says as much itself at unsloth/models/vision.py:984.

The model does its own preprocessing inside `modeling_deepseekocr.py` and
exposes `infer(tokenizer, prompt, image_file, ...)`, which takes a file path
and calls `generate`. This module builds the same tensors `infer` builds, for
`forward` instead, with labels.

Every helper is imported from the model's own remote module rather than
reimplemented. Tiling, padding colour, normalisation and the image-token
arithmetic are all things that can be reproduced *almost* correctly, and a
near-miss here does not raise -- it trains on subtly misaligned image tokens
and produces a model that is quietly worse. Importing removes that whole class
of bug.
"""

import math
import sys

import torch
from PIL import ImageOps

IMAGE_TOKEN_ID = 128815      # from infer()
BOS_ID = 0
EOS_ID = 1
PATCH_SIZE = 16              # processor_config.json
DOWNSAMPLE_RATIO = 4


def remote_module():
    """The trust_remote_code module transformers loaded for this checkpoint."""
    for name, module in sys.modules.items():
        if "modeling_deepseekocr" in name and hasattr(module, "format_messages"):
            return module
    raise RuntimeError(
        "modeling_deepseekocr is not in sys.modules -- load the model with "
        "trust_remote_code=True before constructing the collator")


class DeepseekOCRCollator:
    """(PIL image, target text) -> the tensors DeepseekOCRForCausalLM.forward wants.

    Loss falls on the transcription only: every prompt and image token is set
    to -100, which is this model's equivalent of `train_on_responses_only`.
    """

    def __init__(self, tokenizer, base_size=1024, image_size=640,
                 crop_mode=True, max_len=4096, instruction="<image>\nFree OCR."):
        module = remote_module()
        self.format_messages = module.format_messages
        self.text_encode = module.text_encode
        self.dynamic_preprocess = module.dynamic_preprocess
        self.transform = module.BasicImageTransform(
            mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
        self.tokenizer = tokenizer
        self.base_size = base_size
        self.image_size = image_size
        self.crop_mode = crop_mode
        self.max_len = max_len
        self.instruction = instruction
        self.pad_id = getattr(tokenizer, "pad_token_id", None) or 2

    # -- prompt ------------------------------------------------------------
    def _prompt(self):
        conversation = [
            {"role": "<|User|>", "content": self.instruction, "images": ["x"]},
            {"role": "<|Assistant|>", "content": ""},
        ]
        return self.format_messages(conversations=conversation,
                                    sft_format="plain", system_prompt="")

    # -- images ------------------------------------------------------------
    def _images(self, image):
        """Mirrors infer()'s crop_mode branch."""
        crop_raw, crop_ratio = [], [1, 1]
        if self.crop_mode and not (image.size[0] <= 640 and image.size[1] <= 640):
            crop_raw, crop_ratio = self.dynamic_preprocess(image)

        pad_colour = tuple(int(x * 255) for x in self.transform.mean)
        global_view = ImageOps.pad(image, (self.base_size, self.base_size),
                                   color=pad_colour)
        images_ori = torch.stack([self.transform(global_view)], dim=0)

        width_crop_num, height_crop_num = crop_ratio
        if (width_crop_num > 1 or height_crop_num > 1) and crop_raw:
            images_crop = torch.stack([self.transform(c) for c in crop_raw], dim=0)
        else:
            # infer() uses a zero tensor as the "no local views" sentinel, and
            # forward() tests `torch.sum(patches).item() != 0` for exactly this.
            images_crop = torch.zeros((1, 3, self.base_size, self.base_size))
        return images_crop, images_ori, [width_crop_num, height_crop_num]

    def _image_tokens(self, width_crop_num, height_crop_num):
        num_queries = math.ceil((self.image_size // PATCH_SIZE) / DOWNSAMPLE_RATIO)
        num_queries_base = math.ceil((self.base_size // PATCH_SIZE) / DOWNSAMPLE_RATIO)
        tokens = ([IMAGE_TOKEN_ID] * num_queries_base + [IMAGE_TOKEN_ID]) * num_queries_base
        tokens += [IMAGE_TOKEN_ID]
        if width_crop_num > 1 or height_crop_num > 1:
            tokens += (([IMAGE_TOKEN_ID] * (num_queries * width_crop_num)
                        + [IMAGE_TOKEN_ID]) * (num_queries * height_crop_num))
        return tokens

    # -- one sample --------------------------------------------------------
    def encode(self, image, target):
        prompt = self._prompt()
        splits = prompt.split("<image>")
        images_crop, images_ori, crop_ratio = self._images(image)

        ids, seq_mask = [], []
        head = self.text_encode(self.tokenizer, splits[0], bos=False, eos=False)
        ids += head
        seq_mask += [False] * len(head)

        image_tokens = self._image_tokens(*crop_ratio)
        ids += image_tokens
        seq_mask += [True] * len(image_tokens)

        tail = self.text_encode(self.tokenizer, splits[-1], bos=False, eos=False)
        ids += tail
        seq_mask += [False] * len(tail)

        ids = [BOS_ID] + ids
        seq_mask = [False] + seq_mask
        prompt_len = len(ids)

        # The target is truncated, never the prompt: dropping image tokens would
        # desynchronise them from the features forward() splices in by mask.
        budget = self.max_len - prompt_len - 1
        if budget <= 0:
            raise ValueError(
                f"prompt alone is {prompt_len} tokens, max_len={self.max_len}")
        target_ids = self.text_encode(self.tokenizer, target, bos=False, eos=False)
        truncated = len(target_ids) > budget
        target_ids = target_ids[:budget] + [EOS_ID]

        ids += target_ids
        seq_mask += [False] * len(target_ids)
        labels = [-100] * prompt_len + target_ids

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "images_seq_mask": torch.tensor(seq_mask, dtype=torch.bool),
            "images": (images_crop, images_ori),
            "images_spatial_crop": torch.tensor(crop_ratio, dtype=torch.long),
            "truncated": truncated,
        }

    # -- batch -------------------------------------------------------------
    def __call__(self, features):
        encoded = [self.encode(f["image"], f["text"]) for f in features]
        longest = max(len(e["input_ids"]) for e in encoded)

        def pad(key, value, dtype):
            out = []
            for e in encoded:
                item = e[key]
                fill = torch.full((longest - len(item),), value, dtype=dtype)
                out.append(torch.cat([item, fill]))
            return torch.stack(out)

        attention = torch.stack([
            torch.cat([torch.ones(len(e["input_ids"]), dtype=torch.long),
                       torch.zeros(longest - len(e["input_ids"]), dtype=torch.long)])
            for e in encoded])

        return {
            "input_ids": pad("input_ids", self.pad_id, torch.long),
            "labels": pad("labels", -100, torch.long),
            "images_seq_mask": pad("images_seq_mask", False, torch.bool),
            "attention_mask": attention,
            # forward() does `zip(images, images_spatial_crop)`, so this stays a
            # list of (patches, global) tuples -- one per batch item.
            "images": [e["images"] for e in encoded],
            "images_spatial_crop": torch.stack(
                [e["images_spatial_crop"] for e in encoded]),
        }
