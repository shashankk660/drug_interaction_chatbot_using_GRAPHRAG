"""
DDI Graph RAG Chatbot — Streamlit UI
Run: streamlit run app.py
"""
import os
import streamlit as st
from dotenv import load_dotenv
from chatbot.rag_chain import RAGChain

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="DDI Drug Interaction Chatbot",
    page_icon="💊",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")

    gemini_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Get a free key at https://aistudio.google.com/apikey",
    )
    neo4j_uri  = st.text_input("Neo4j URI",      value="bolt://localhost:7687")
    neo4j_user = st.text_input("Neo4j Username", value="neo4j")
    neo4j_pass = st.text_input("Neo4j Password", value="password", type="password")
    top_k      = st.slider("Top-K passages to retrieve", 1, 10, 5)

    st.divider()
    st.markdown("**Example queries**")
    examples = [
        "What are the interactions of metformin?",
        "How does digoxin interact with other drugs?",
        "What is the mechanism of NSAIDs drug interactions?",
        "Are there any interactions between Acarbose and sulfonylureas?",
        "What drugs should not be taken with ORENCIA?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["prefill"] = ex

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# ── Init session state ────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# ── Header ────────────────────────────────────────────────────────────
st.title("💊 DDI Drug Interaction Chatbot")
st.caption("Graph RAG · DDI Corpus · Neo4j · Gemini")

# ── Chat history ──────────────────────────────────────────────────────
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📚 Sources & graph triples", expanded=False):
                st.markdown("**Retrieved passages:**")
                for i, p in enumerate(msg["sources"]["passages"], 1):
                    st.markdown(
                        f"`{i}.` **{p['drug']}** ({p['drug_type']}) "
                        f"— score `{p['score']}`  \n{p['text']}"
                    )
                if msg["sources"]["triples"]:
                    st.markdown("**Graph triples:**")
                    for a, rel, b in msg["sources"]["triples"]:
                        st.markdown(f"- `{a}` → **{rel}** → `{b}`")

# ── Input ─────────────────────────────────────────────────────────────
prefill = st.session_state.pop("prefill", "")
user_input = st.chat_input("Ask about drug interactions...") or prefill

if user_input:
    if not gemini_key:
        st.error("Please enter your Gemini API key in the sidebar.")
        st.stop()

    # Show user message
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Retrieving from Neo4j + generating answer..."):
            try:
                chain = RAGChain(
                    neo4j_uri=neo4j_uri,
                    neo4j_username=neo4j_user,
                    neo4j_password=neo4j_pass,
                    gemini_api_key=gemini_key,
                    top_k=top_k,
                )
                result = chain.run(user_input)
                chain.close()

                st.markdown(result["answer"])

                with st.expander("📚 Sources & graph triples", expanded=False):
                    st.markdown("**Retrieved passages:**")
                    for i, p in enumerate(result["retrieved_passages"], 1):
                        st.markdown(
                            f"`{i}.` **{p['drug']}** ({p['drug_type']}) "
                            f"— score `{p['score']}`  \n{p['text']}"
                        )
                    if result["graph_triples"]:
                        st.markdown("**Graph triples:**")
                        for a, rel, b in result["graph_triples"]:
                            st.markdown(f"- `{a}` → **{rel}** → `{b}`")

                st.session_state["messages"].append({
                    "role":    "assistant",
                    "content": result["answer"],
                    "sources": {
                        "passages": result["retrieved_passages"],
                        "triples":  result["graph_triples"],
                    },
                })

            except Exception as e:
                st.error(f"Error: {e}")
