import hashlib
import json
import os
import random
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset as HFDataset
from PIL import Image
from torch.utils.data import Dataset

Document = Union[str, Image.Image]


class Corpus:
    """
    Corpus class for handling retrieving with simple mapping.
    This class is meant to be overridden by the user to handle their own corpus.

    Args:
        corpus_data (List[Dict[str, Any]]): List of dictionaries containing doc data.
        docid_to_idx_mapping (Optional[Dict[str, int]]): Optional mapping from doc IDs to indices.
    """

    def __init__(
        self,
        corpus_data: List[Dict[str, Any]],
        docid_to_idx_mapping: Optional[Dict[str, int]] = None,
        doc_column_name: str = "doc",
    ):
        """
        Initialize the corpus with the provided data.
        """
        self.corpus_data = corpus_data
        self.docid_to_idx_mapping = docid_to_idx_mapping
        self.doc_column_name = doc_column_name

        assert isinstance(
            self.corpus_data,
            (list, Dataset, HFDataset),
        ), "Corpus data must be a map-style dataset"

        assert self.doc_column_name in self.corpus_data[0], f"Corpus data must contain a column {self.doc_column_name}."

    def __len__(self) -> int:
        """
        Return the number of docs in the corpus.

        Returns:
            int: The number of docs in the corpus.
        """
        return len(self.corpus_data)

    def retrieve(self, docid: Any) -> Document:
        """
        Get the corpus row from the given Doc ID.

        Args:
            docid (str): The id of the document.

        Returns:
            Document: The document retrieved from the corpus.
        """
        if self.docid_to_idx_mapping is not None:
            doc_idx = self.docid_to_idx_mapping[docid]
        else:
            doc_idx = docid
        return self.corpus_data[doc_idx][self.doc_column_name]


class ColPaliEngineDataset(Dataset):
    # Output keys
    QUERY_KEY = "query"
    POS_TARGET_KEY = "pos_target"
    NEG_TARGET_KEY = "neg_target"

    def __init__(
        self,
        data: List[Dict[str, Any]],
        corpus: Optional[Corpus] = None,
        query_column_name: str = "query",
        pos_target_column_name: str = "pos_target",
        neg_target_column_name: str = None,
        num_negatives: int = 3,
    ):
        """
        Initialize the dataset with the provided data and external document corpus.

        Args:
            data (Dict[str, List[Any]]): A dictionary containing the dataset samples.
            corpus (Optional[Corpus]): An optional external document corpus to retrieve
            documents (images) from.
        """
        self.data = data
        self.corpus = corpus

        # Column args
        self.query_column_name = query_column_name
        self.pos_target_column_name = pos_target_column_name
        self.neg_target_column_name = neg_target_column_name

        self.num_negatives = num_negatives
        assert isinstance(
            self.data,
            (list, Dataset, HFDataset),
        ), "Data must be a map-style dataset"

        assert self.query_column_name in self.data[0], f"Data must contain the {self.query_column_name} column"
        assert self.pos_target_column_name in self.data[0], f"Data must contain a {self.pos_target_column_name} column"
        if self.neg_target_column_name is not None:
            assert self.neg_target_column_name in self.data[0], (
                f"Data must contain a {self.neg_target_column_name} column"
            )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.data[idx]

        query = sample[self.query_column_name]

        pos_targets = sample[self.pos_target_column_name]
        if not isinstance(pos_targets, list):
            pos_targets = [pos_targets]

        if self.neg_target_column_name is not None:
            neg_targets = sample[self.neg_target_column_name]
            if not isinstance(neg_targets, list):
                neg_targets = [neg_targets]
        else:
            neg_targets = None

        # If an external document corpus is provided, retrieve the documents from it.
        if self.corpus is not None:
            pos_targets = [self.corpus.retrieve(doc_id) for doc_id in pos_targets]
            if neg_targets is not None:
                # to avoid oveflowing CPU memory
                if len(neg_targets) > self.num_negatives:
                    neg_targets = random.sample(neg_targets, self.num_negatives)
                neg_targets = [self.corpus.retrieve(doc_id) for doc_id in neg_targets]

        return {
            self.QUERY_KEY: query,
            self.POS_TARGET_KEY: pos_targets,
            self.NEG_TARGET_KEY: neg_targets,
        }


class PreprocessedCorpus:
    """
    Corpus that returns precomputed vision encoder hidden states.

    Supports two storage backends (auto-detected):
        - HF Dataset (hf_dataset/ subdir): Arrow-backed, memory-mapped (preferred)
        - Legacy safetensors: individual .safetensors files per image (backward compat)

    Lookup modes:
        - manifest-based: structural key → content hash → HF Dataset row (preferred)
        - positional: direct index into HF Dataset (no manifest file)
        - legacy: PIL Image → MD5(pixel bytes) → safetensors file (backward compat)
    """

    @classmethod
    def from_dirs(cls, dirs: List[str]) -> "PreprocessedCorpus":
        """Load from multiple subset directories and merge their manifests in memory."""
        if len(dirs) == 1:
            return cls(dirs[0])
        shards = [cls(d) for d in dirs]
        merged = cls.__new__(cls)
        merged._init_merged(shards)
        return merged

    def _init_merged(self, shards: List["PreprocessedCorpus"]):
        from safetensors.torch import load as safetensors_load_bytes
        from safetensors.torch import load_file
        self._load_file = load_file
        self._load_bytes = safetensors_load_bytes
        self.preprocessed_dir = None

        self._shard_manifest: Dict[str, tuple] = {}
        for shard_idx, shard in enumerate(shards):
            if shard.use_manifest:
                for key, content_hash in shard.manifest.items():
                    self._shard_manifest[key] = (shard_idx, content_hash)
        self.manifest = {k: v[1] for k, v in self._shard_manifest.items()}
        self.use_manifest = bool(self._shard_manifest)
        self._shards = shards
        self._use_hf = False
        self._hf_dataset = None
        self._key_to_row = None

    def __init__(self, preprocessed_dir: str):
        from safetensors.torch import load as safetensors_load_bytes
        from safetensors.torch import load_file
        self._load_file = load_file
        self._load_bytes = safetensors_load_bytes
        self.preprocessed_dir = preprocessed_dir
        assert os.path.isdir(self.preprocessed_dir), (
            f"Preprocessed directory {self.preprocessed_dir} does not exist."
        )

        hf_dataset_path = os.path.join(self.preprocessed_dir, "hf_dataset")
        if os.path.isdir(hf_dataset_path):
            from datasets import load_from_disk, concatenate_datasets
            subset_dirs = sorted(
                (d for d in os.listdir(hf_dataset_path)
                 if d.startswith("subset_") and os.path.isdir(os.path.join(hf_dataset_path, d))),
                key=lambda d: int(d.split("_")[1])
            )
            if subset_dirs:
                shards = [
                    load_from_disk(os.path.join(hf_dataset_path, s))
                    for s in subset_dirs
                ]
                self._shards = shards
                self._shard_offsets = []
                offset = 0
                for s in shards:
                    self._shard_offsets.append(offset)
                    offset += len(s)
                self._hf_dataset = concatenate_datasets(shards)
            else:
                self._hf_dataset = load_from_disk(hf_dataset_path)
            self._key_to_row = None
            self._use_hf = True
        else:
            self._hf_dataset = None
            self._key_to_row = None
            self._use_hf = False

        manifest_path = os.path.join(self.preprocessed_dir, "manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, "r") as f:
                self.manifest = json.load(f)
            self.use_manifest = True
        elif self._use_hf:
            self.manifest = None
            self.use_manifest = False
        else:
            self.manifest = None
            self.use_manifest = False

    def _load_from_hf(self, content_hash: str) -> Dict[str, torch.Tensor]:
        row_idx = int(content_hash.split("_")[-1])
        data_bytes = self._hf_dataset[row_idx]["data"]
        return self._load_bytes(data_bytes)

    @staticmethod
    def image_to_hash(image: Image.Image) -> str:
        return hashlib.md5(image.tobytes()).hexdigest()

    def retrieve(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        h = self.image_to_hash(image)
        path = os.path.join(self.preprocessed_dir, f"{h}.safetensors")
        return self._load_file(path)

    def retrieve_by_idx(self, idx: int) -> Dict[str, torch.Tensor]:
        if hasattr(self, "_shard_offsets") and self._shard_offsets:
            shard_idx = 0
            for i, start in enumerate(self._shard_offsets):
                if start <= idx:
                    shard_idx = i
            local_idx = idx - self._shard_offsets[shard_idx]
            data_bytes = self._shards[shard_idx][local_idx]["data"]
        else:
            data_bytes = self._hf_dataset[idx]["data"]
        return self._load_bytes(data_bytes)

    def retrieve_by_key(self, key: str) -> Dict[str, torch.Tensor]:
        if hasattr(self, "_shards") and hasattr(self, "_shard_manifest"):
            shard_idx, content_hash = self._shard_manifest[key]
            return self._shards[shard_idx]._retrieve_by_hash(content_hash)
        return self._retrieve_by_hash(self.manifest[key])

    def _retrieve_by_hash(self, content_hash: str) -> Dict[str, torch.Tensor]:
        if content_hash.endswith(".safetensors"):
            content_hash = content_hash[:-len(".safetensors")]
        if self._use_hf:
            return self._load_from_hf(content_hash)
        path = os.path.join(self.preprocessed_dir, f"{content_hash}.safetensors")
        return self._load_file(path)


class PreprocessedDataset(Dataset):
    """
    Wraps an existing ColPaliEngineDataset and swaps PIL Images for precomputed
    tensor dicts loaded via PreprocessedCorpus.
    """

    QUERY_KEY = ColPaliEngineDataset.QUERY_KEY
    POS_TARGET_KEY = ColPaliEngineDataset.POS_TARGET_KEY
    NEG_TARGET_KEY = ColPaliEngineDataset.NEG_TARGET_KEY

    def __init__(
        self,
        base_dataset: "ColPaliEngineDataset",
        preprocessed_corpus: PreprocessedCorpus,
        dataset_name: str = None,
        ds_idx: int = 0,
        sub_idx: int = 0,
        seed: int = 42,
    ):
        self.base_dataset = base_dataset
        self.preprocessed_corpus = preprocessed_corpus
        self.dataset_name = dataset_name
        self.ds_idx = ds_idx
        self.sub_idx = sub_idx
        self.use_manifest = (
            preprocessed_corpus.use_manifest
            and dataset_name is not None
        )
        self.use_positional = (
            preprocessed_corpus._use_hf
            and not self.use_manifest
        )
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def _make_key(self, sample_idx: int, field: str, position: int) -> str:
        return f"{self.dataset_name}_{self.ds_idx}_{self.sub_idx}_{sample_idx}_{field}_{position}"

    def _resolve(self, item):
        if isinstance(item, Image.Image):
            return self.preprocessed_corpus.retrieve(item)
        return item

    def _resolve_by_key(self, key: str):
        if key in self.preprocessed_corpus.manifest:
            return self.preprocessed_corpus.retrieve_by_key(key)
        return None

    def _getitem_manifest(self, idx: int) -> Dict[str, Any]:
        raw = self.base_dataset.data[idx]
        bd = self.base_dataset

        query_raw = raw[bd.query_column_name]
        query_key = self._make_key(idx, "query", 0)
        resolved = self._resolve_by_key(query_key)
        query = resolved if resolved is not None else query_raw

        pos_raw = raw[bd.pos_target_column_name]
        if not isinstance(pos_raw, list):
            pos_raw = [pos_raw]
        pos_targets = []
        for i, val in enumerate(pos_raw):
            key = self._make_key(idx, "pos_target", i)
            resolved = self._resolve_by_key(key)
            if resolved is not None:
                pos_targets.append(resolved)
            elif bd.corpus is not None:
                pos_targets.append(bd.corpus.retrieve(val))
            else:
                pos_targets.append(val)

        neg_targets = None
        if bd.neg_target_column_name is not None:
            manifest_negs = []
            for i in range(bd.num_negatives):
                key = self._make_key(idx, "neg_target", i)
                resolved = self._resolve_by_key(key)
                if resolved is not None:
                    manifest_negs.append(resolved)
                else:
                    break
            if manifest_negs:
                neg_targets = manifest_negs
            else:
                neg_raw = raw[bd.neg_target_column_name]
                if not isinstance(neg_raw, list):
                    neg_raw = [neg_raw]
                if len(neg_raw) > bd.num_negatives:
                    neg_raw = random.sample(neg_raw, bd.num_negatives)
                neg_targets = []
                for val in neg_raw:
                    if bd.corpus is not None:
                        neg_targets.append(bd.corpus.retrieve(val))
                    else:
                        neg_targets.append(val)

        return {
            self.QUERY_KEY: query,
            self.POS_TARGET_KEY: pos_targets,
            self.NEG_TARGET_KEY: neg_targets,
        }

    def _getitem_legacy(self, idx: int) -> Dict[str, Any]:
        sample = self.base_dataset[idx]

        query = sample[self.QUERY_KEY]
        if isinstance(query, Image.Image):
            query = self._resolve(query)
        elif isinstance(query, list):
            query = [self._resolve(q) for q in query]

        pos_targets = sample[self.POS_TARGET_KEY]
        if isinstance(pos_targets, list):
            pos_targets = [self._resolve(t) for t in pos_targets]
        else:
            pos_targets = self._resolve(pos_targets)

        neg_targets = sample[self.NEG_TARGET_KEY]
        if neg_targets is not None:
            if isinstance(neg_targets, list):
                neg_targets = [self._resolve(t) for t in neg_targets]
            else:
                neg_targets = self._resolve(neg_targets)

        return {
            self.QUERY_KEY: query,
            self.POS_TARGET_KEY: pos_targets,
            self.NEG_TARGET_KEY: neg_targets,
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.use_manifest:
            return self._getitem_manifest(idx)
        if self.use_positional:
            sample = self.base_dataset[idx]
            query = sample[self.QUERY_KEY]
            if isinstance(query, list):
                query = random.choice(query)
            corpus_idx = sample.get("corpus_idx", idx)
            return {
                self.QUERY_KEY: query,
                self.POS_TARGET_KEY: [self.preprocessed_corpus.retrieve_by_idx(corpus_idx)],
                self.NEG_TARGET_KEY: None,
            }
        return self._getitem_legacy(idx)

    def take(self, n: int) -> "ColPaliEngineDataset":
        """
        Take the first n samples from the dataset.

        Args:
            n (int): The number of samples to take.

        Returns:
            ColPaliEngineDataset: A new dataset containing the first n samples.
        """
        return self.__class__(
            self.data.take(n),
            self.corpus,
            self.query_column_name,
            self.pos_target_column_name,
            self.neg_target_column_name,
        )
