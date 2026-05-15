"""
Neo4j storage layer for the DDI Graph RAG pipeline.

Neo4j schema
────────────
(:Drug {
    entity_id    : str   -- unique node key
    name         : str
    type         : str   -- DRUG | BRAND | GROUP | DRUG_N
    doc_id       : str
    passage_text : str
    embedding    : list[float]   -- 384-dim, stored on the vector index
    start_offset : int
    end_offset   : int
})

(:Drug)-[:INTERACTS_WITH {
    relation_id  : str
    type         : str   -- MECHANISM | EFFECT | ADVISE | INT
    doc_id       : str
    passage_text : str
    arg1_name    : str
    arg2_name    : str
}]->(:Drug)

Vector index on Drug.embedding (384-dim, cosine similarity).

Requirements
────────────
pip install neo4j>=5.19.0
Neo4j ≥ 5.11 for native vector index support (no APOC needed for vector search).
"""
import logging
import networkx as nx
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


class Neo4jStore:
    BATCH_SIZE = 100

    def __init__(self, uri: str, username: str, password: str):
        self._driver = GraphDatabase.driver(uri, auth=(username, password))
        logger.info("Neo4j connected  uri=%s", uri)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._driver.close()
        logger.info("Neo4j connection closed")

    # ------------------------------------------------------------------
    # Schema setup
    # ------------------------------------------------------------------

    def setup_schema(self) -> None:
        """Create uniqueness constraint on Drug.entity_id."""
        with self._driver.session() as session:
            session.run(
                "CREATE CONSTRAINT drug_entity_id IF NOT EXISTS "
                "FOR (d:Drug) REQUIRE d.entity_id IS UNIQUE"
            )
        logger.info("Schema constraint created: Drug.entity_id is UNIQUE")

    def create_vector_index(
        self,
        index_name: str = "drug_passage_embedding",
        embedding_dim: int = 384,
        similarity: str = "cosine",
    ) -> None:
        """
        Create a native Neo4j vector index for semantic search.
        Requires Neo4j ≥ 5.11.
        """
        cypher = (
            f"CREATE VECTOR INDEX `{index_name}` IF NOT EXISTS "
            f"FOR (d:Drug) ON d.embedding "
            f"OPTIONS {{indexConfig: {{"
            f"  `vector.dimensions`: {embedding_dim},"
            f"  `vector.similarity_function`: '{similarity}'"
            f"}}}}"
        )
        with self._driver.session() as session:
            session.run(cypher)
        logger.info(
            "Vector index '%s' ready  dim=%d  similarity=%s",
            index_name, embedding_dim, similarity,
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_graph(self, G: nx.DiGraph) -> None:
        """Ingest all nodes and edges from a NetworkX DiGraph into Neo4j."""
        nodes = [{"entity_id": nid, **data} for nid, data in G.nodes(data=True)]
        edges = [{"src": src, "dst": dst, **data} for src, dst, data in G.edges(data=True)]
        self._ingest_nodes(nodes)
        self._ingest_edges(edges)

    def _ingest_nodes(self, nodes: list[dict]) -> None:
        cypher = """
        UNWIND $batch AS row
        MERGE (d:Drug {entity_id: row.entity_id})
        SET d.name         = row.name,
            d.type         = row.type,
            d.doc_id       = row.doc_id,
            d.passage_text = row.passage_text,
            d.start_offset = row.start_offset,
            d.end_offset   = row.end_offset,
            d.embedding    = row.embedding
        """
        self._run_batched(cypher, nodes, label="nodes")

    def _ingest_edges(self, edges: list[dict]) -> None:
        cypher = """
        UNWIND $batch AS row
        MATCH (a:Drug {entity_id: row.src})
        MATCH (b:Drug {entity_id: row.dst})
        MERGE (a)-[r:INTERACTS_WITH {relation_id: row.relation_id}]->(b)
        SET r.type         = row.type,
            r.doc_id       = row.doc_id,
            r.passage_text = row.passage_text,
            r.arg1_name    = row.arg1_name,
            r.arg2_name    = row.arg2_name
        """
        self._run_batched(cypher, edges, label="edges")

    def _run_batched(self, cypher: str, records: list[dict], label: str = "") -> None:
        total = len(records)
        inserted = 0
        with self._driver.session() as session:
            for i in range(0, total, self.BATCH_SIZE):
                batch = records[i: i + self.BATCH_SIZE]
                # Ensure numpy arrays are converted to plain lists
                for rec in batch:
                    emb = rec.get("embedding")
                    if emb is not None and hasattr(emb, "tolist"):
                        rec["embedding"] = emb.tolist()
                session.run(cypher, batch=batch)
                inserted += len(batch)
        logger.info("Ingested %d %s", inserted, label)

    # ------------------------------------------------------------------
    # Retrieval  (called by GraphRetriever)
    # ------------------------------------------------------------------

    def vector_search(
        self,
        query_embedding: list[float],
        index_name: str = "drug_passage_embedding",
        top_k: int = 5,
    ) -> list[dict]:
        """
        Semantic vector search.
        Returns top-k Drug nodes ordered by cosine similarity to query_embedding.
        """
        cypher = """
        CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
        YIELD node, score
        RETURN node.entity_id    AS entity_id,
               node.name         AS name,
               node.type         AS type,
               node.doc_id       AS doc_id,
               node.passage_text AS passage_text,
               score
        ORDER BY score DESC
        """
        with self._driver.session() as session:
            result = session.run(
                cypher,
                index_name=index_name,
                top_k=top_k,
                embedding=query_embedding,
            )
            return [dict(r) for r in result]

    def get_direct_interactions(self, entity_id: str) -> list[dict]:
        """
        1-hop neighborhood: all drugs directly connected to entity_id.
        Does NOT require APOC.
        """
        cypher = """
        MATCH (d:Drug {entity_id: $entity_id})-[r:INTERACTS_WITH]-(neighbor:Drug)
        RETURN d.name           AS drug_name,
               r.type           AS ddi_type,
               r.passage_text   AS context,
               neighbor.name    AS neighbor_name,
               neighbor.type    AS neighbor_type
        ORDER BY r.type
        """
        with self._driver.session() as session:
            result = session.run(cypher, entity_id=entity_id)
            return [dict(r) for r in result]

    def get_interactions_by_type(self, ddi_type: str, limit: int = 20) -> list[dict]:
        """
        Return all drug pairs with a specific DDI type (e.g. 'MECHANISM').
        Useful for exploratory queries.
        """
        cypher = """
        MATCH (a:Drug)-[r:INTERACTS_WITH {type: $ddi_type}]->(b:Drug)
        RETURN a.name AS drug_a, b.name AS drug_b,
               r.passage_text AS context, r.doc_id AS doc_id
        LIMIT $limit
        """
        with self._driver.session() as session:
            result = session.run(cypher, ddi_type=ddi_type, limit=limit)
            return [dict(r) for r in result]

    def search_drug_by_name(self, name: str) -> list[dict]:
        """Case-insensitive drug name lookup."""
        cypher = """
        MATCH (d:Drug)
        WHERE toLower(d.name) CONTAINS toLower($name)
        RETURN d.entity_id AS entity_id, d.name AS name,
               d.type AS type, d.doc_id AS doc_id
        LIMIT 20
        """
        with self._driver.session() as session:
            result = session.run(cypher, name=name)
            return [dict(r) for r in result]

    def graph_stats(self) -> dict:
        """Return basic graph statistics from Neo4j."""
        with self._driver.session() as session:
            nodes = session.run("MATCH (d:Drug) RETURN count(d) AS n").single()["n"]
            edges = session.run("MATCH ()-[r:INTERACTS_WITH]->() RETURN count(r) AS n").single()["n"]
            types = session.run(
                "MATCH ()-[r:INTERACTS_WITH]->() "
                "RETURN r.type AS t, count(*) AS n ORDER BY n DESC"
            )
            return {
                "nodes": nodes,
                "edges": edges,
                "edge_types": {r["t"]: r["n"] for r in types},
            }

    def clear_all(self) -> None:
        """⚠️  Deletes ALL nodes and edges. Use with caution."""
        with self._driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.warning("All Neo4j nodes and relationships deleted")
