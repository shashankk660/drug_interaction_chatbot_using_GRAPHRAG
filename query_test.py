"""
Test the Graph RAG retriever.
Run: python query_test.py
"""
from graph.neo4j_store import Neo4jStore
from graph.graph_retriever import GraphRetriever

NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "password"

store = Neo4jStore(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
retriever = GraphRetriever(store=store, top_k=5)

print("\n" + "="*60)
print("DDI Graph RAG — Interactive Query")
print("Type a drug interaction question. Type 'quit' to exit.")
print("="*60)

# --- preset examples to try ---
examples = [
    "What are the interactions of metformin?",
    "How does digoxin interact with other drugs?",
    "What is the mechanism of NSAIDs drug interactions?",
]

print("\nExample queries:")
for i, q in enumerate(examples, 1):
    print(f"  {i}. {q}")

print()
while True:
    query = input("Your query: ").strip()
    if query.lower() in ("quit", "exit", "q"):
        break
    if not query:
        continue

    result = retriever.retrieve(query)
    print("\n" + result["combined_context"])
    print(f"\n→ {len(result['retrieved_passages'])} passages  |  {len(result['graph_triples'])} graph triples\n")

store.close()
