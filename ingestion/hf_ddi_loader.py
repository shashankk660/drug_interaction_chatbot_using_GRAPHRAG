"""
Loads bigbio/ddi_corpus from HuggingFace.

Usage:
    from datasets import load_dataset
    ds = load_dataset("bigbio/ddi_corpus", "ddi_corpus_bigbio_kb")

Each document has:
    - id / document_id : str
    - passages         : list of {id, type, text: [str], offsets: [[int,int]]}
    - entities         : list of {id, type, text: [str], offsets: [[int,int]]}
    - relations        : list of {id, type, arg1_id, arg2_id}
    - events           : list (empty in this corpus)
    - coreferences     : list (empty in this corpus)
"""
import logging
from typing import Union
from datasets import load_dataset, DatasetDict, Dataset

logger = logging.getLogger(__name__)


class HFDDILoader:
    DATASET_NAME = "bigbio/ddi_corpus"

    def __init__(
        self,
        config_name: str = "ddi_corpus_bigbio_kb",
        split: str = "all",
    ):
        """
        Args:
            config_name: HuggingFace config subset name.
                         Use 'ddi_corpus_bigbio_kb' for pre-parsed entities + relations.
            split: 'train' | 'test' | 'all'
                   'all' returns a combined list from both splits.
        """
        self.config_name = config_name
        self.split = split

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> Union[Dataset, list[dict]]:
        """
        Load the dataset.
        - split='all'   → returns a combined list[dict] (train + test merged)
        - split='train' → returns HuggingFace Dataset for the train split
        - split='test'  → returns HuggingFace Dataset for the test split
        """
        if self.split == "all":
            return self.load_combined()

        dataset: Dataset = load_dataset(
            self.DATASET_NAME, self.config_name, split=self.split
        )
        logger.info(
            f"Loaded {len(dataset)} documents  "
            f"(config={self.config_name}, split={self.split})"
        )
        return dataset

    def load_combined(self) -> list[dict]:
        """
        Load train + test, tag each doc with its source split, return as flat list.
        Total ≈ 1 017 documents (714 train + 303 test).
        """
        full: DatasetDict = load_dataset(self.DATASET_NAME, self.config_name)
        combined: list[dict] = []
        for split_name, split_data in full.items():
            for doc in split_data:
                entry = dict(doc)
                entry["_split"] = split_name
                combined.append(entry)
        logger.info(
            f"Combined {len(combined)} documents from "
            f"{list(full.keys())}  (config={self.config_name})"
        )
        return combined

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def preview(self, n: int = 3) -> None:
        """Pretty-print the first n documents from the train split."""
        dataset: Dataset = load_dataset(
            self.DATASET_NAME, self.config_name, split="train"
        )
        for i, doc in enumerate(dataset):
            if i >= n:
                break
            print(f"\n{'='*60}")
            print(f"Doc {i+1}: {doc['document_id']}")
            for passage in doc.get("passages", []):
                text = passage["text"][0] if passage.get("text") else ""
                print(f"  Passage: {text[:250]}{'...' if len(text) > 250 else ''}")
            entities = doc.get("entities", [])
            print(
                f"  Entities ({len(entities)}): "
                f"{[e['text'][0] for e in entities[:6]]}"
            )
            relations = doc.get("relations", [])
            print(
                f"  Relations ({len(relations)}): "
                f"{[(r['type'], r['arg1_id'][-4:], r['arg2_id'][-4:]) for r in relations[:4]]}"
            )

    def dataset_stats(self) -> dict:
        """Return basic stats about the full dataset."""
        full: DatasetDict = load_dataset(self.DATASET_NAME, self.config_name)
        stats: dict = {}
        for split_name, split_data in full.items():
            n_entities = sum(len(d.get("entities", [])) for d in split_data)
            n_relations = sum(len(d.get("relations", [])) for d in split_data)
            stats[split_name] = {
                "docs": len(split_data),
                "entities": n_entities,
                "relations": n_relations,
            }
        return stats
