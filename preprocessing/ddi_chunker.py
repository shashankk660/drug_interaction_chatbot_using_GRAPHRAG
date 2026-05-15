"""
Chunks DDI passages for embedding.

DDI passages are short (50–400 tokens on average) so most fit in one chunk.
Longer drug-label texts are split with overlap; entity and relation metadata
is forwarded to every chunk so the graph context is preserved.
"""
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class DDIChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_document(self, doc: dict) -> dict:
        """Split passage_text into chunks; attach entity/relation metadata to each."""
        doc = dict(doc)
        text = doc.get("passage_text", "")
        if not text:
            doc["chunks"] = []
            return doc

        raw_chunks = self._splitter.split_text(text)
        chunks = []
        for idx, chunk_text in enumerate(raw_chunks):
            chunks.append({
                "chunk_id":    f"{doc['doc_id']}__chunk_{idx}",
                "doc_id":      doc["doc_id"],
                "chunk_index": idx,
                "text":        chunk_text,
                "entities":    doc.get("entities", []),
                "relations":   doc.get("relations", []),
                "embedding":   None,
            })

        doc["chunks"] = chunks
        return doc

    def chunk_batch(self, docs: list[dict]) -> list[dict]:
        result = [self.chunk_document(d) for d in docs]
        total_chunks = sum(len(d["chunks"]) for d in result)
        logger.info(
            "Chunked %d documents → %d total chunks  "
            "(chunk_size=%d, overlap=%d)",
            len(result), total_chunks, self.chunk_size, self.chunk_overlap,
        )
        return result
