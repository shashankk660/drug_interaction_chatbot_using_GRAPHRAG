"""
RAG chain: combines GraphRetriever (Neo4j) + GeminiLLM.

Usage:
    chain = RAGChain(neo4j_uri, neo4j_user, neo4j_pass, gemini_api_key)
    result = chain.run("What are the interactions of metformin?")
    print(result["answer"])
"""
from graph.neo4j_store import Neo4jStore
from graph.graph_retriever import GraphRetriever
from chatbot.gemini_llm import GeminiLLM


class RAGChain:
    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        gemini_api_key: str | None = None,
        top_k: int = 5,
    ):
        self.store = Neo4jStore(neo4j_uri, neo4j_username, neo4j_password)
        self.retriever = GraphRetriever(store=self.store, top_k=top_k)
        self.llm = GeminiLLM(api_key=gemini_api_key)

    def run(self, query: str) -> dict:
        """
        Full RAG pipeline:
          1. Retrieve relevant passages + graph triples from Neo4j
          2. Generate answer with Gemini

        Returns:
            {
                "answer"            : str,
                "retrieved_passages": list,
                "graph_triples"     : list,
                "combined_context"  : str,
            }
        """
        retrieval = self.retriever.retrieve(query)
        answer = self.llm.answer(
            query=query,
            context=retrieval["combined_context"],
        )
        return {
            "answer":             answer,
            "retrieved_passages": retrieval["retrieved_passages"],
            "graph_triples":      retrieval["graph_triples"],
            "combined_context":   retrieval["combined_context"],
        }

    def close(self):
        self.store.close()
