"""
Central configuration for the DDI Graph RAG pipeline.
All values can be overridden via environment variables.
"""
import os
from dataclasses import dataclass, field


@dataclass
class DDISettings:
    # ------------------------------------------------------------------ #
    # HuggingFace dataset
    # ------------------------------------------------------------------ #
    HF_DATASET: str = "bigbio/ddi_corpus"
    # ddi_corpus_bigbio_kb  → structured (entities + relations parsed)  ✅ recommended
    # ddi_corpus_source     → raw XML-converted format
    HF_CONFIG: str = "ddi_corpus_source"
    # "train" | "test" | "all"  (all = train + test combined)
    HF_SPLIT: str = "all"

    # ------------------------------------------------------------------ #
    # Preprocessing
    # ------------------------------------------------------------------ #
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50

    # ------------------------------------------------------------------ #
    # Embedding model  (same as existing pipeline — no new download)
    # ------------------------------------------------------------------ #
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # ------------------------------------------------------------------ #
    # Neo4j connection
    # ------------------------------------------------------------------ #
    NEO4J_URI: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    NEO4J_USERNAME: str = field(default_factory=lambda: os.getenv("NEO4J_USERNAME", "neo4j"))
    NEO4J_PASSWORD: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "password"))

    # ------------------------------------------------------------------ #
    # Vector index
    # ------------------------------------------------------------------ #
    VECTOR_INDEX_NAME: str = "drug_passage_embedding"
    SIMILARITY_FUNCTION: str = "cosine"   # cosine | euclidean
    TOP_K: int = 5

    # ------------------------------------------------------------------ #
    # DDI schema constants
    # ------------------------------------------------------------------ #
    ENTITY_TYPES: list = field(default_factory=lambda: ["DRUG", "BRAND", "GROUP", "DRUG_N"])
    RELATION_TYPES: list = field(default_factory=lambda: ["MECHANISM", "EFFECT", "ADVISE", "INT"])

    # ------------------------------------------------------------------ #
    # Ingestion batching
    # ------------------------------------------------------------------ #
    NEO4J_BATCH_SIZE: int = 100
    EMBEDDING_BATCH_SIZE: int = 64
