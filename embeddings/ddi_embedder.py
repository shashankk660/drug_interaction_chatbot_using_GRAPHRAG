"""
Generates sentence embeddings for DDI passage chunks.
Reuses the same model as the existing pipeline (all-MiniLM-L6-v2).

- Each chunk gets its own embedding vector.
- Each document gets a doc-level embedding = mean of its chunk embeddings.
  This doc-level embedding is what gets stored on the Neo4j Drug node.
"""
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logger = logging.getLogger(__name__)


class DDIEmbedder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
    ):
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.embedding_dim: int = self.model.get_sentence_embedding_dimension()
        logger.info("Embedding dimension: %d", self.embedding_dim)

    # ------------------------------------------------------------------
    # Core encode
    # ------------------------------------------------------------------

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a flat list of strings → numpy array shape (n, dim)."""
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,   # unit-norm → cosine sim = dot product
        )

    # ------------------------------------------------------------------
    # Document-level
    # ------------------------------------------------------------------

    def embed_document(self, doc: dict) -> dict:
        """
        Embeds all chunks of a document.
        Adds 'embedding' (list[float]) to each chunk dict.
        Adds doc-level 'embedding' = mean of chunk embeddings.
        """
        doc = dict(doc)
        chunks = doc.get("chunks", [])
        if not chunks:
            doc["embedding"] = None
            return doc

        texts = [c["text"] for c in chunks]
        embeddings: np.ndarray = self.embed_texts(texts)

        for chunk, emb in zip(chunks, embeddings):
            chunk["embedding"] = emb.tolist()

        doc["embedding"] = embeddings.mean(axis=0).tolist()
        doc["chunks"] = chunks
        return doc

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def embed_batch(self, docs: list[dict]) -> list[dict]:
        result = []
        for doc in tqdm(docs, desc="Embedding documents"):
            result.append(self.embed_document(doc))
        logger.info("Embedded %d documents", len(result))
        return result
