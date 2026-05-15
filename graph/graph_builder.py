"""
Builds an in-memory NetworkX DiGraph from embedded DDI documents.

Graph schema
────────────
Nodes  →  drug entities
    node_id   = entity_id  (unique per entity mention in a document)
    name      = drug name string
    type      = DRUG | BRAND | GROUP | DRUG_N
    doc_id    = source document
    embedding = 384-dim float list  (passage-level, for Neo4j vector index)
    passage_text = raw passage string

Edges  →  drug-drug interactions
    src / dst  = entity_ids
    type       = MECHANISM | EFFECT | ADVISE | INT
    relation_id = original relation id
    doc_id     = source document
    passage_text = context sentence

This graph is passed directly to Neo4jStore.ingest_graph().
"""
import logging
import networkx as nx

logger = logging.getLogger(__name__)


class GraphBuilder:

    def build(self, docs: list[dict]) -> nx.DiGraph:
        """Build a DiGraph from a list of embedded + parsed documents."""
        G = nx.DiGraph()
        node_count = self._add_nodes(G, docs)
        edge_count = self._add_edges(G, docs)
        logger.info(
            "Graph built — %d nodes added, %d edges added  "
            "(%d nodes total, %d edges total)",
            node_count, edge_count, G.number_of_nodes(), G.number_of_edges(),
        )
        return G

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def _add_nodes(self, G: nx.DiGraph, docs: list[dict]) -> int:
        added = 0
        for doc in docs:
            embedding = doc.get("embedding")
            passage_text = doc.get("passage_text", "")
            for entity in doc.get("entities", []):
                eid = entity["entity_id"]
                if eid not in G:
                    G.add_node(
                        eid,
                        name=entity.get("name", ""),
                        type=entity.get("type", "DRUG"),
                        doc_id=entity.get("doc_id", ""),
                        embedding=embedding,
                        passage_text=passage_text,
                        start_offset=entity.get("start_offset", 0),
                        end_offset=entity.get("end_offset", 0),
                    )
                    added += 1
        return added

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------

    def _add_edges(self, G: nx.DiGraph, docs: list[dict]) -> int:
        added = 0
        for doc in docs:
            passage_text = doc.get("passage_text", "")
            for rel in doc.get("relations", []):
                src = rel["arg1_id"]
                dst = rel["arg2_id"]
                if src in G and dst in G:
                    G.add_edge(
                        src,
                        dst,
                        relation_id=rel.get("relation_id", ""),
                        type=rel.get("type", ""),
                        doc_id=rel.get("doc_id", ""),
                        passage_text=passage_text,
                        arg1_name=rel.get("arg1_name", ""),
                        arg2_name=rel.get("arg2_name", ""),
                    )
                    added += 1
                else:
                    logger.debug(
                        "Skipping edge %s→%s: one or both nodes missing",
                        src, dst,
                    )
        return added

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self, G: nx.DiGraph) -> dict:
        node_types: dict[str, int] = {}
        for _, data in G.nodes(data=True):
            t = data.get("type", "UNKNOWN")
            node_types[t] = node_types.get(t, 0) + 1

        edge_types: dict[str, int] = {}
        for _, _, data in G.edges(data=True):
            t = data.get("type", "UNKNOWN")
            edge_types[t] = edge_types.get(t, 0) + 1

        return {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "node_types": node_types,
            "edge_types": edge_types,
        }
