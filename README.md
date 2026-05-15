# DDI Graph RAG Chatbot

A **Graph RAG** (Retrieval-Augmented Generation) chatbot for drug-drug interaction (DDI) queries, built on top of the [DDI Corpus](https://huggingface.co/datasets/bigbio/ddi_corpus) from HuggingFace.

It combines **Neo4j** (graph database + vector index) with **OpenAI GPT-4o-mini** to answer drug interaction questions using both semantic search and knowledge graph traversal.

---

## Architecture

```
DDI Corpus (HuggingFace)
        ↓
Ingestion → Parse → Validate
        ↓
Clean → Chunk (langchain)
        ↓
Embed (all-MiniLM-L6-v2, local)
        ↓
Neo4j  ←── Vector Index (384-dim cosine)
       └──  Graph  (Drug nodes + INTERACTS_WITH edges)
        ↓
Query: Name lookup + Vector search + Graph traversal
        ↓
GPT-4o-mini → Answer
        ↓
Streamlit UI
```

**Graph schema:**
- **Nodes** → `(:Drug {entity_id, name, type, embedding, passage_text})`
- **Edges** → `(:Drug)-[:INTERACTS_WITH {type}]->(:Drug)`
- **Edge types** → `MECHANISM`, `EFFECT`, `ADVISE`, `INT`
- **Node types** → `DRUG`, `BRAND`, `GROUP`, `DRUG_N`

---

## Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Python | 3.11+ | |
| Docker | any | for Neo4j |
| OpenAI API key | — | [platform.openai.com](https://platform.openai.com) |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/ddi-graph-rag.git
cd ddi-graph-rag
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements_ddi.txt
pip install openai streamlit python-dotenv
```

### 4. Start Neo4j with Docker

```bash
docker run --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:5.19
```

Neo4j browser will be available at `http://localhost:7474`

### 5. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=your_openai_api_key_here
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=password
```

---

## Usage

### Step 1 — Build the knowledge graph (run once)

This downloads the DDI corpus, processes it, generates embeddings, and stores everything in Neo4j.

```bash
python main_ddi.py
```

Expected output:
```
[1/8] Loading DDI corpus from HuggingFace ...  → 1017 documents
[2/8] Parsing DDI documents ...                → 1017 parsed
[3/8] Validating ...                           → 1017 passed
[4/8] Cleaning passage text ...
[5/8] Chunking passages ...                    → 3217 chunks
[6/8] Generating embeddings ...                → ~1 min on CPU
[7/8] Building knowledge graph ...
[8/8] Storing in Neo4j ...
Pipeline complete. Neo4j is ready for Graph RAG queries.
```

> **Note:** You only need to run this once. Neo4j persists data to disk.

### Step 2 — Launch the chatbot

```bash
streamlit run app.py --server.fileWatcherType none
```

Open `http://localhost:8501` in your browser.

---

## Project Structure

```
ddi_graph_pipeline/
├── main_ddi.py                  # Pipeline entry point (run once)
├── app.py                       # Streamlit chatbot UI
├── requirements_ddi.txt         # Python dependencies
├── .env.example                 # Environment variable template
│
├── config/
│   └── ddi_settings.py          # Central configuration
│
├── ingestion/
│   ├── hf_ddi_loader.py         # HuggingFace dataset loader
│   ├── ddi_parser.py            # Parse passages, entities, relations
│   └── ddi_validator.py         # Validate parsed documents
│
├── preprocessing/
│   ├── ddi_cleaner.py           # Clean passage text
│   └── ddi_chunker.py           # Split long passages into chunks
│
├── embeddings/
│   └── ddi_embedder.py          # Generate embeddings (all-MiniLM-L6-v2)
│
├── graph/
│   ├── graph_builder.py         # Build NetworkX graph
│   ├── neo4j_store.py           # Neo4j ingestion + vector index + queries
│   └── graph_retriever.py       # Graph RAG retrieval logic
│
└── chatbot/
    ├── gemini_llm.py            # OpenAI GPT-4o-mini wrapper
    └── rag_chain.py             # RAG chain (retriever + LLM)
```

---

## Example Queries

```
What are the interactions of digoxin?
What are the interactions of metformin?
What drugs interact with NSAIDs?
Tell me about Plenaxis drug interactions
What is the interaction between digoxin and metformin?
What happens when NSAIDs and corticosteroids are taken together?
What are the MECHANISM type interactions involving digoxin?
Which drugs should not be combined with TNF blocking agents?
```

---

## Dataset

**DDI Corpus** — `bigbio/ddi_corpus` from HuggingFace  
1,017 drug-drug interaction documents from DrugBank and MedLine  
- 4 relation types: `MECHANISM`, `EFFECT`, `ADVISE`, `INT`
- 4 entity types: `DRUG`, `BRAND`, `GROUP`, `DRUG_N`

---

## Configuration

All settings are in `config/ddi_settings.py`:

| Setting | Default | Description |
|---|---|---|
| `HF_CONFIG` | `ddi_corpus_source` | HuggingFace dataset config |
| `CHUNK_SIZE` | `512` | Text chunk size |
| `CHUNK_OVERLAP` | `50` | Chunk overlap |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `EMBEDDING_DIM` | `384` | Embedding dimensions |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection |
| `TOP_K` | `5` | Number of passages to retrieve |

---

## Restarting Neo4j

If you restart your machine, Neo4j container stops. Restart it with:

```bash
docker start neo4j
```

Data is persisted — no need to re-run `main_ddi.py`.

---

## Built With

- [HuggingFace Datasets](https://huggingface.co/datasets/bigbio/ddi_corpus) — DDI corpus
- [sentence-transformers](https://www.sbert.net/) — Local embeddings (all-MiniLM-L6-v2)
- [Neo4j](https://neo4j.com/) — Graph database + vector index
- [LangChain Text Splitters](https://python.langchain.com/) — Text chunking
- [OpenAI](https://openai.com/) — GPT-4o-mini for answer generation
- [Streamlit](https://streamlit.io/) — Web UI
