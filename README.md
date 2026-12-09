
# Advanced RAG Agent with Context Compression & Semantic Memory

An advanced Retrieval-Augmented Generation (RAG) application that combines hybrid search, parent-document retrieval, Cohere reranking, context compression, and long-term semantic memory to generate relevant and personalized responses.

## 1. Project Overview

Traditional RAG systems can retrieve irrelevant information, pass excessive context to LLMs, and fail to remember user preferences across conversations.

This project addresses these challenges through:

- Hybrid retrieval using dense semantic search and sparse BM25 search.
- Reciprocal Rank Fusion (RRF) to combine retrieval results.
- Parent-document retrieval to provide larger contextual passages.
- Cohere reranking to prioritize relevant documents.
- Context compression to reduce retrieved content to the top five documents.
- Mem0-based semantic memory to retain user preferences across sessions.
- Groq-powered LLM generation.
- FastAPI endpoints with retrieval, reranking, generation, and total latency metrics.

## 2. Architecture

```text
                 User Query
                     |
                     v
              FastAPI /api/chat
                     |
          +----------+----------+
          |                     |
          v                     v
    Hybrid Retrieval       Semantic Memory
          |                     |
     +----+----+                |
     |         |                |
     v         v                |
 Dense Search  BM25             |
     |         |                |
     +----+----+                |
          |                     |
          v                     |
   Reciprocal Rank Fusion       |
          |                     |
          v                     |
   Parent Document Retrieval    |
          |                     |
          v                     |
    Cohere Reranking            |
          |                     |
          v                     |
    Context Compression         |
       (Top 5)                  |
          |                     |
          +----------+----------+
                     |
                     v
               Groq LLM
                     |
                     v
              Final Response
                     |
                     v
              API Telemetry
```

## 3. Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| LLM | Groq |
| LLM Framework | LangChain |
| Embeddings | Cohere |
| Reranking | Cohere Rerank |
| Vector Database | Qdrant |
| Sparse Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Parent Retrieval | ParentDocumentRetriever |
| Semantic Memory | Mem0 |
| PDF Processing | PyPDF |
| Testing | Pytest |
| API Testing | Postman |

## 4. Project Structure

```text
advanced-rag-memory-agent/
|
|-- app/
|   |-- api/
|   |   |-- routes.py
|   |   |-- schemas.py
|   |
|   |-- core/
|   |   |-- config.py
|   |
|   |-- ingestion/
|   |   |-- document_loader.py
|   |   |-- chunker.py
|   |
|   |-- memory/
|   |   |-- memory_service.py
|   |
|   |-- retrieval/
|   |   |-- vector_store.py
|   |   |-- sparse_search.py
|   |   |-- hybrid_search.py
|   |   |-- parent_retriever.py
|   |   |-- reranking.py
|   |   |-- cohere_reranker.py
|   |   |-- compression_retriever.py
|   |
|   |-- services/
|       |-- embedding_service.py
|       |-- llm_service.py
|       |-- chat_service.py
|
|-- config/
|-- data/
|   |-- documents/
|   |-- qdrant_documents/
|   |-- parent_documents/
|   |-- mem0_qdrant/
|
|-- postman/
|   |-- Advanced_RAG_Agent.postman_collection.json
|
|-- tests/
|-- main.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- README.md
```

## 5. Prerequisites

- Python 3.11
- Git
- Groq API key
- Cohere API key
- Postman (optional, for API testing)

## 6. Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd advanced-rag-memory-agent
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```cmd
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 7. Environment Configuration

Create a `.env` file in the project root.

Configure the following variables:

```env
COHERE_API_KEY=your_cohere_api_key
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual `.env` file or expose API keys publicly.

## 8. Run the Application

Start the FastAPI server:

```bash
python -m uvicorn main:app --reload
```

Application:

```text
http://127.0.0.1:8000
```

Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

## 9. API Endpoints

### POST /api/chat

Accepts a user query, user ID, and session ID. Retrieves relevant documents and semantic memories, generates a response, and saves useful user preferences.

Request:

```json
{
  "query": "Write a quick merge sort routine.",
  "user_id": "usr_99",
  "session_id": "session_02"
}
```

Response structure:

```json
{
  "answer": "Generated response",
  "user_id": "usr_99",
  "session_id": "session_02",
  "retrieval_latency_ms": 10.5,
  "rerank_latency_ms": 20.5,
  "generation_latency_ms": 300.5,
  "total_latency_ms": 350.5
}
```

Latency values above are illustrative, not measured results.

### GET /api/users/{user_id}/memories

Retrieves saved semantic memories for a user.

Example:

```text
GET /api/users/usr_99/memories
```

### GET /health

Checks whether the application is running.

## 10. Postman Testing

Import this collection into Postman:

```text
postman/Advanced_RAG_Agent.postman_collection.json
```

The collection contains:

1. Health Check
2. Root Endpoint
3. Chat - Save User Preferences
4. Chat - Test Semantic Memory
5. Get User Memories

To test cross-session memory:

First send:

```json
{
  "query": "Hello! I work in Python and prefer brief, code-only responses.",
  "user_id": "usr_99",
  "session_id": "session_01"
}
```

Then send a new request with:

```json
{
  "query": "Write a quick merge sort routine.",
  "user_id": "usr_99",
  "session_id": "session_02"
}
```

The agent should use the saved Python and response-style preferences.

## 11. Running Tests

Run the complete test suite:

```bash
python -m pytest -v
```

The project currently has 12 automated tests covering:

- API endpoint behavior.
- Request validation.
- Hybrid retrieval.
- Dense and sparse result fusion.
- Reciprocal Rank Fusion.
- Cohere reranking threshold filtering.
- Context compression.
- Empty-result handling.

## 12. Persistent Storage

The project uses local persistent storage:

- `data/qdrant_documents/` - document vectors.
- `data/parent_documents/` - parent document storage.
- `data/mem0_qdrant/` - semantic memory storage.
- `data/index_manifest.json` - indexed PDF hash manifest.

Unchanged PDFs are not indexed repeatedly. If a previously indexed PDF changes, the current implementation stops and requires the existing index to be reset before re-indexing.

## 13. Key Features

- Hybrid dense and sparse retrieval.
- Parent-child document retrieval.
- Reciprocal Rank Fusion.
- Cohere relevance reranking.
- Context compression with a top-five result limit.
- Long-term semantic memory.
- Cross-session preference retrieval.
- Groq-based response generation.
- FastAPI integration.
- Latency telemetry.
- Automated testing.

## 14. Future Improvements

- Support multiple PDF documents and document uploads.
- Add document-level metadata filtering.
- Implement safe index versioning and automatic re-indexing.
- Add authentication and user access controls.
- Improve retrieval evaluation with benchmark datasets.
- Add structured logging and monitoring.

## License

Add your chosen open-source license before publishing the repository.
