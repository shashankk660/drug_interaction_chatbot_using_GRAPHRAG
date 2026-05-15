"""
Graph RAG retrieval logic.

Retrieval steps
───────────────
1. Direct drug name match from query words (fast, exact)
2. Vector search → top-k Drug nodes by cosine similarity (semantic fallback)
3. Merge results — direct name matches ranked first
4. Graph traversal → collect drug-drug interaction triples
5. Return structured context dict ready for LLM prompting.
"""
import logging
from sentence_transformers import SentenceTransformer
from graph.neo4j_store import Neo4jStore

logger = logging.getLogger(__name__)


class GraphRetriever:
    def __init__(
        self,
        store: Neo4jStore,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_name: str = "drug_passage_embedding",
        top_k: int = 5,
    ):
        self.store = store
        self.index_name = index_name
        self.top_k = top_k
        logger.info("Loading retrieval model: %s", model_name)
        self.model = SentenceTransformer(model_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> dict:
        """Full Graph RAG retrieval for a natural-language query."""

        # Step 1 — direct drug name match from query words
        words = [w.strip("?.,;:()") for w in query.split()]
        direct_hits = []
        seen_direct = set()
        for word in words:
            if len(word) > 3:
                results = self.store.search_drug_by_name(word)
                for r in results:
                    if r["entity_id"] not in seen_direct:
                        r["score"] = 1.0   # boost direct name matches
                        direct_hits.append(r)
                        seen_direct.add(r["entity_id"])
        logger.info("Direct name search: %d hits", len(direct_hits))

        # Step 2 — vector search
        query_embedding = self.model.encode(
            query, normalize_embeddings=True
        ).tolist()
        vector_hits = self.store.vector_search(
            query_embedding=query_embedding,
            index_name=self.index_name,
            top_k=self.top_k,
        )
        logger.info("Vector search: %d hits for query '%s...'", len(vector_hits), query[:60])

        # Step 3 — merge: direct hits first, then vector hits
        seen_ids = set()
        merged_hits = []
        for hit in direct_hits:
            if hit["entity_id"] not in seen_ids:
                merged_hits.append(hit)
                seen_ids.add(hit["entity_id"])
        for hit in vector_hits:
            if hit["entity_id"] not in seen_ids:
                merged_hits.append(hit)
                seen_ids.add(hit["entity_id"])

        # Step 4 — graph traversal + dedup passages
        retrieved_passages: list[dict] = []
        seen_passages: set[str] = set()
        graph_triples: list[tuple] = []

        for hit in merged_hits[:self.top_k]:
            passage = hit.get("passage_text", "")
            if passage and passage not in seen_passages:
                retrieved_passages.append({
                    "text":      passage,
                    "score":     round(hit.get("score", 0.0), 4),
                    "drug":      hit.get("name", ""),
                    "drug_type": hit.get("type", ""),
                })
                seen_passages.add(passage)

            entity_id = hit.get("entity_id", "")
            if entity_id:
                interactions = self.store.get_direct_interactions(entity_id)
                for row in interactions:
                    triple = (
                        row.get("drug_name", ""),
                        row.get("ddi_type", ""),
                        row.get("neighbor_name", ""),
                    )
                    if triple not in graph_triples:
                        graph_triples.append(triple)

        combined_context = self._format_context(retrieved_passages, graph_triples)

        return {
            "query":               query,
            "retrieved_passages":  retrieved_passages,
            "graph_triples":       graph_triples,
            "combined_context":    combined_context,
            "vector_hits":         vector_hits,
        }

    # ------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------

    def _format_context(self, passages: list[dict], triples: list[tuple]) -> str:
        lines: list[str] = []
        lines.append("=== Relevant Drug Interaction Passages ===")
        for i, p in enumerate(passages, 1):
            lines.append(f"\n[{i}] {p['drug']} ({p['drug_type']})  score={p['score']}")
            lines.append(p["text"])
        if triples:
            lines.append("\n=== Knowledge Graph: Drug–Drug Interactions ===")
            for drug_a, ddi_type, drug_b in triples:
                lines.append(f"  {drug_a}  --[{ddi_type}]-->  {drug_b}")
        return "\n".join(lines)

    def print_context(self, query: str) -> None:
        result = self.retrieve(query)
        print(result["combined_context"])
        print(f"\n→ {len(result['retrieved_passages'])} passages, "
              f"{len(result['graph_triples'])} triples")