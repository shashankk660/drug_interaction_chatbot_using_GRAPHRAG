"""
DDI Graph RAG Pipeline — Entry Point
─────────────────────────────────────
Runs the full indexing pipeline:

  HuggingFace DDI corpus
      ↓  hf_ddi_loader  (ingestion)
      ↓  ddi_parser     (ingestion)
      ↓  ddi_validator  (ingestion)
      ↓  ddi_cleaner    (preprocessing)
      ↓  ddi_chunker    (preprocessing)
      ↓  ddi_embedder   (embeddings)
      ↓  graph_builder  (graph)
      ↓  neo4j_store    (graph)  ← final Graph RAG-ready vector+graph DB

Usage:
    python main_ddi.py

Environment variables (or set in config/ddi_settings.py):
    NEO4J_URI       bolt://localhost:7687
    NEO4J_USERNAME  neo4j
    NEO4J_PASSWORD  your_password
"""
import logging
import sys
from config.ddi_settings import DDISettings
from ingestion.hf_ddi_loader import HFDDILoader
from ingestion.ddi_parser import DDIParser
from ingestion.ddi_validator import DDIValidator
from preprocessing.ddi_cleaner import DDICleaner
from preprocessing.ddi_chunker import DDIChunker
from embeddings.ddi_embedder import DDIEmbedder
from graph.graph_builder import GraphBuilder
from graph.neo4j_store import Neo4jStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def run_pipeline(settings: DDISettings | None = None) -> None:
    if settings is None:
        settings = DDISettings()

    logger.info("=" * 60)
    logger.info("DDI Graph RAG Pipeline starting")
    logger.info("=" * 60)

    # ── 1. Load ──────────────────────────────────────────────────────
    logger.info("[1/8] Loading DDI corpus from HuggingFace ...")
    loader = HFDDILoader(config_name=settings.HF_CONFIG, split=settings.HF_SPLIT)
    raw_dataset = loader.load()

    # ── 2. Parse ─────────────────────────────────────────────────────
    logger.info("[2/8] Parsing DDI documents ...")
    parser = DDIParser()
    parsed_docs = parser.parse_dataset(raw_dataset)

    # ── 3. Validate ──────────────────────────────────────────────────
    logger.info("[3/8] Validating ...")
    validator = DDIValidator()
    valid_docs = validator.validate(parsed_docs)

    # ── 4. Clean ─────────────────────────────────────────────────────
    logger.info("[4/8] Cleaning passage text ...")
    cleaner = DDICleaner()
    cleaned_docs = cleaner.clean_batch(valid_docs)

    # ── 5. Chunk ─────────────────────────────────────────────────────
    logger.info("[5/8] Chunking passages ...")
    chunker = DDIChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    chunked_docs = chunker.chunk_batch(cleaned_docs)

    # ── 6. Embed ─────────────────────────────────────────────────────
    logger.info("[6/8] Generating embeddings ...")
    embedder = DDIEmbedder(
        model_name=settings.EMBEDDING_MODEL,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
    )
    embedded_docs = embedder.embed_batch(chunked_docs)

    # ── 7. Build graph ───────────────────────────────────────────────
    logger.info("[7/8] Building knowledge graph ...")
    builder = GraphBuilder()
    graph = builder.build(embedded_docs)
    stats = builder.stats(graph)
    logger.info(
        "Graph: %d nodes  %d edges  node_types=%s  edge_types=%s",
        stats["nodes"], stats["edges"], stats["node_types"], stats["edge_types"],
    )

    # ── 8. Store in Neo4j ────────────────────────────────────────────
    logger.info("[8/8] Storing in Neo4j ...")
    with Neo4jStore(
        uri=settings.NEO4J_URI,
        username=settings.NEO4J_USERNAME,
        password=settings.NEO4J_PASSWORD,
    ) as store:
        store.setup_schema()
        store.ingest_graph(graph)
        store.create_vector_index(
            index_name=settings.VECTOR_INDEX_NAME,
            embedding_dim=settings.EMBEDDING_DIM,
            similarity=settings.SIMILARITY_FUNCTION,
        )
        db_stats = store.graph_stats()
        logger.info(
            "Neo4j — nodes=%d  edges=%d  edge_types=%s",
            db_stats["nodes"], db_stats["edges"], db_stats["edge_types"],
        )

    logger.info("=" * 60)
    logger.info("Pipeline complete. Neo4j is ready for Graph RAG queries.")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_pipeline()
