# Legal (Tax & GST) Agentic RAG

An Agentic Retrieval-Augmented Generation (RAG) assistant for **Indian Income Tax and GST** legal research, powered by **Groq (`openai/gpt-oss-120b`)**, **CrewAI**, **FastMCP**, **ChromaDB**, and local open-source **HuggingFace embeddings** (`sentence-transformers/all-MiniLM-L6-v2`).

## Architecture

- **`rag.py`**: Loads PDFs from `data/document/tax` and `data/document/gst` (or `Legal_data/documents/{income_tax,gst}`), chunks them with page & domain metadata (`"domain": "tax"` or `"domain": "gst"`), and indexes them into ChromaDB using local open-source embeddings (zero OpenAI dependency).
- **`mcp_server.py`**: Exposes domain-aware MCP tools (`search_tax_law`, `search_gst_law`, `search_legal_documents`, `list_legal_sources`) over `stdio`.
- **`agent.py`**: Configures the CrewAI `Legal Tax & GST Research Assistant` agent backed by Groq (`openai/gpt-oss-120b`) and the MCP tools, enforcing source citations, Tax vs. GST distinction, anti-hallucination grounding, and a legal disclaimer.
- **`api.py`**: FastAPI service exposing `/ask` and `/sources`.
- **`app.py`**: Streamlit chat interface with a Knowledge Base sidebar.

## Setup & Installation
 
1. **Configure environment variables**:
   Copy `.env.example` to `.env` and set your Groq API key:
   ```bash
   cp .env.example .env
   ```
   ```env
   GROQ_API_KEY="your_groq_api_key"
   GROQ_MODEL="openai/gpt-oss-120b"
   EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
   DOCS_DIR="Legal_data/documents"
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Or with `uv`: `uv sync`)*

3. **Prepare & index legal documents**:
   Place your PDFs under `data/document/tax/` and `data/document/gst/` (or set `DOCS_DIR=Legal_data/documents`), then run:
   ```bash
   python rag.py --reindex
   ```

## Running the Application

- **Streamlit UI**:
  ```bash
  streamlit run app.py
  ```
- **FastAPI Backend**:
  ```bash
  uvicorn api:app --reload
  ```
- **CLI Agent Test**:
  ```bash
  python agent.py
  ```

## Docker Deployment

1. Ensure `.env` exists with your `GROQ_API_KEY`.
2. Build and start both the Streamlit UI (`:8501`) and FastAPI backend (`:8000`):
   ```bash
   docker compose up --build
   ```
   *(To index documents inside the container: `docker compose run --rm api python rag.py --reindex`)*

## Evaluation

Run the evaluation suite (offline IR metrics or full Groq end-to-end):
```bash
python eval.py
python eval.py --with-agent --delay 25
```
See `evaluation_result.md` for benchmark results.

