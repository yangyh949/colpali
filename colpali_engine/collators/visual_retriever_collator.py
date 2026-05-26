import random
from typing import Any, Dict, List, Optional, Union

import torch
from PIL.Image import Image

from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.models.paligemma import ColPaliProcessor
from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor

N_AUGMENTATION_TOKENS = 10


def prefix_keys(data: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    return {f"{prefix}{k}": v for k, v in data.items()}


class VisualRetrieverCollator:
    """
    Collator for training vision retrieval models.
    """

    # Prefixes
    query_prefix = "query_"
    pos_doc_prefix = "doc_"
    neg_doc_prefix = "neg_doc_"

    def __init__(
        self,
        processor: BaseVisualRetrieverProcessor,
        max_length: int = 2048,
    ):
        self.processor = processor
        self.max_length = max_length
        self.image_token_id = None

        if isinstance(self.processor, (ColPaliProcessor,)):
            image_token = "<image>"
            try:
                idx = self.processor.tokenizer.additional_special_tokens.index(image_token)
                self.image_token_id = self.processor.tokenizer.additional_special_tokens_ids[idx]
            except ValueError:
                self.image_token_id = None

        if isinstance(self.processor, ColPaliProcessor) and self.processor.tokenizer.padding_side != "right":
            self.processor.tokenizer.padding_side = "right"

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        queries: List[Union[None, str, Image]] = []
        pos_targets: List[Union[str, Image]] = []
        neg_targets: List[Union[str, Image]] = []

        for example in examples:
            assert ColPaliEngineDataset.QUERY_KEY in example, f"Missing {ColPaliEngineDataset.QUERY_KEY} in example."
            query = example[ColPaliEngineDataset.QUERY_KEY]
            sampled_query = random.choice(query) if isinstance(query, list) else query
            queries.append(sampled_query)

            assert ColPaliEngineDataset.POS_TARGET_KEY in example, (
                f"Missing {ColPaliEngineDataset.POS_TARGET_KEY} in example."
            )
            pos_tgt = example[ColPaliEngineDataset.POS_TARGET_KEY]
            sample_pos = random.choice(pos_tgt) if isinstance(pos_tgt, list) else pos_tgt
            pos_targets.append(sample_pos)

            neg_tgt = example.get(ColPaliEngineDataset.NEG_TARGET_KEY, None)
            if neg_tgt is not None:
                neg_targets.append(neg_tgt)

        assert all(isinstance(q, str) for q in queries), (
            "All queries must be strings, this collator does not support images in queries."
        )

        queries = [
            self.processor.query_prefix + q + self.processor.query_augmentation_token * N_AUGMENTATION_TOKENS
            for q in queries
        ]
        batch_query = self.auto_collate(queries, key_prefix=self.query_prefix)
        batch_pos_target = self.auto_collate(pos_targets, key_prefix=self.pos_doc_prefix)
        batch_neg_target = self.auto_collate(neg_targets, key_prefix=self.neg_doc_prefix) if neg_targets else {}

        return {
            **batch_query,
            **batch_pos_target,
            **batch_neg_target,
        }

    @staticmethod
    def _pad_and_stack(tensors: List[torch.Tensor], padding_side: str = "left", pad_value: int = 0) -> torch.Tensor:
        """Pad a list of variable-length tensors along dim 0 and stack into a batch."""
        if tensors[0].dim() == 0:
            return torch.stack(tensors)

        max_len = max(t.shape[0] for t in tensors)
        padded = []
        for t in tensors:
            pad_size = max_len - t.shape[0]
            if pad_size > 0:
                pad_spec = [0] * (2 * (t.dim() - 1))
                if padding_side == "left":
                    pad_spec += [pad_size, 0]
                else:
                    pad_spec += [0, pad_size]
                t = torch.nn.functional.pad(t, pad_spec, value=pad_value)
            padded.append(t)
        return torch.stack(padded)

    def _build_input_ids_for_preprocessed(self, num_image_tokens: int) -> torch.Tensor:
        """Build input_ids for a preprocessed sample from the visual prompt prefix."""
        if not hasattr(self, "_prompt_parts"):
            prompt = self.processor.visual_prompt_prefix
            image_token = self.processor.image_token
            before, after = prompt.split(image_token, 1)
            tok = self.processor.tokenizer
            ids_before = tok.encode(before, add_special_tokens=False)
            ids_after = tok.encode(after, add_special_tokens=False)
            self._prompt_parts = (ids_before, ids_after)
            self._image_token_id_for_prompt = tok.convert_tokens_to_ids(image_token)

        ids_before, ids_after = self._prompt_parts
        image_token_id = self._image_token_id_for_prompt
        full_ids = ids_before + [image_token_id] * num_image_tokens + ids_after
        return torch.tensor(full_ids, dtype=torch.int64)

    def _collate_preprocessed(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Collate a batch of preprocessed tensor dicts with left-padding."""
        input_ids_list = []
        attn_mask_list = []
        ihs_list = []

        for item in batch:
            ihs = item["image_hidden_states"]  # (num_images, patches, dim)

            if "input_ids" in item:
                ids = item["input_ids"]
                if ids.dim() == 2:
                    ids = ids.squeeze(0)
                mask = item.get("attention_mask", torch.ones(ids.shape[0], dtype=torch.int64))
                if mask.dim() == 2:
                    mask = mask.squeeze(0)
            else:
                num_image_tokens = ihs.shape[0] * ihs.shape[1]
                ids = self._build_input_ids_for_preprocessed(num_image_tokens)
                mask = torch.ones(ids.shape[0], dtype=torch.int64)

            if self.max_length and ids.shape[0] > self.max_length:
                ids = ids[:self.max_length]
                mask = mask[:self.max_length]
            input_ids_list.append(ids.long())
            attn_mask_list.append(mask.long())
            ihs_list.append(ihs)

        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", 0) or 0
        # Stack ihs: each item is (num_images, patches, dim) → (batch, num_images, patches, dim)
        # then flatten to (batch*num_images, patches, dim) as inputs_merger expects 3D
        ihs_stacked = self._pad_and_stack(ihs_list, padding_side="left", pad_value=0)
        ihs_stacked = ihs_stacked.view(-1, ihs_stacked.shape[-2], ihs_stacked.shape[-1])
        return {
            "input_ids": self._pad_and_stack(input_ids_list, padding_side="left", pad_value=pad_token_id),
            "attention_mask": self._pad_and_stack(attn_mask_list, padding_side="left", pad_value=0),
            "image_hidden_states": ihs_stacked,
        }

    def auto_collate(self, batch: List[Union[str, Image]], key_prefix: str = "") -> Dict[str, Any]:
        """Automatically collate a batch of documents."""
        all_types = set(type(item) for item in batch)
        if str in all_types and Image in all_types:
            raise ValueError(f"Batch contains mixed types: {all_types}. Expected all items to be of the same type.")
        if isinstance(batch[0], dict):
            proc_batch = self._collate_preprocessed(batch)
        elif isinstance(batch[0], str):
            proc_batch = self.processor.process_texts(texts=batch)
        elif isinstance(batch[0], Image):
            proc_batch = self.processor.process_images(images=batch)
        elif isinstance(batch[0], list):
            batch_size = len(batch)
            if isinstance(batch[0][0], dict):
                all_dicts = [d for dicts in batch for d in dicts]
                num_negatives = len(all_dicts) // batch_size
                proc_batch = self._collate_preprocessed(all_dicts)
            elif isinstance(batch[0][0], str):
                all_texts = [text for texts in batch for text in texts]
                num_negatives = len(all_texts) // batch_size
                proc_batch = self.processor.process_texts(texts=all_texts)
            elif isinstance(batch[0][0], Image):
                all_imgs = [img for imgs in batch for img in imgs]
                num_negatives = len(all_imgs) // batch_size
                proc_batch = self.processor.process_images(images=all_imgs)
            else:
                raise ValueError(f"Unsupported batch type: {type(batch[0][0])}. Expected str, Image, or dict.")
            for k, v in proc_batch.items():
                if isinstance(v, torch.Tensor):
                    proc_batch[k] = v.view(batch_size, num_negatives, *v.shape[1:])
        else:
            raise ValueError(f"Unsupported batch type: {type(batch[0])}. Expected str or Image.")
        return prefix_keys(proc_batch, key_prefix)
