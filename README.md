# 📄 PDF RAG with FAISS — Vector Store in Memory

A minimal but complete **Retrieval-Augmented Generation (RAG)** pipeline that loads a PDF, chunks and embeds it, persists a FAISS vector store to disk, and uses a retrieval chain to answer questions about the document.

---

## What It Does

1. **Loads** a PDF file using `PyPDFLoader`
2. **Splits** it into 1,000-character chunks with 10-character overlap
3. **Embeds** each chunk using OpenAI embeddings
4. **Saves** the vector store to disk as a FAISS index
5. **Reloads** the index from disk (demonstrating persistence)
6. **Answers** a question against the document using a retrieval chain

---

## Architecture

```mermaid
flowchart TD
    PDF[PDF File] --> LOAD[PyPDFLoader\nload pages]
    LOAD --> SPLIT[CharacterTextSplitter\nchunk size 1000\noverlap 10]
    SPLIT --> EMBED[OpenAI Embeddings\ntext-embedding-ada-002]
    EMBED --> FAISS_SAVE[FAISS Vector Store\nsave to disk]

    FAISS_SAVE --> FAISS_LOAD[FAISS Vector Store\nload from disk]
    FAISS_LOAD --> RETRIEVER[Retriever\nsimilarity search]

    QUERY([User Question]) --> CHAIN[Retrieval Chain\nretrieve + stuff docs + OpenAI LLM]
    RETRIEVER --> CHAIN
    CHAIN --> ANSWER([Answer])
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Document loading | LangChain `PyPDFLoader` |
| Text splitting | `CharacterTextSplitter` |
| Embeddings | OpenAI `text-embedding-ada-002` |
| Vector store | FAISS (persisted to `faiss_index_react/`) |
| Retrieval chain | `create_retrieval_chain` + `create_stuff_documents_chain` |
| LLM | OpenAI (via `langchain_openai.OpenAI`) |
| Prompt | LangChain Hub `langchain-ai/retrieval-qa-chat` |

---

## Project Structure

```
vectorstore-in-memory/
├── main.py                  # Full RAG pipeline
├── file-sample_150kB.pdf    # Sample PDF document
└── faiss_index_react/       # Persisted FAISS index (generated on first run)
    ├── index.faiss
    └── index.pkl
```

---

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (or export directly):
```env
OPENAI_API_KEY=your_openai_key
```

Run:
```bash
python main.py
```

On first run, the FAISS index is built and saved. Subsequent runs load it from disk directly.

---

## Key Concepts Demonstrated

- **RAG pipeline fundamentals** — the complete load → split → embed → store → retrieve → generate flow in one file
- **FAISS persistence** — `save_local` / `load_local` shows how to avoid re-embedding on every run
- **Stuff documents chain** — retrieved chunks are "stuffed" into the prompt context for the LLM
- **LangChain hub prompts** — `hub.pull("langchain-ai/retrieval-qa-chat")` pulls a production-ready RAG prompt
