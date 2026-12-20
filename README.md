# RAG PDF Chatbot

A local, free-to-run chatbot that answers questions from your own PDF documents using Retrieval-Augmented Generation (RAG). Upload PDFs, ask questions in a chat interface, and get answers grounded in the document text with source and page citations. If the answer is not in the documents, the chatbot says so instead of guessing.

Everything runs on your own machine: no API keys, no paid services, and your documents never leave your computer.

## Features

- Upload and process multiple PDFs from the sidebar
- Chat interface with conversation history
- Answers grounded only in the uploaded documents
- Source and page citation with every answer
- Sources panel showing the retrieved chunks and their similarity scores
- Two-layer refusal: a similarity threshold rejects unrelated questions before the LLM is called, and the prompt instructs the model to refuse when the context does not contain the answer
- Clear Chat button to reset the conversation
- Clean error message if Ollama is not running

## How It Works

```text
PDF files
   |
   v
PyPDFLoader            one Document per page, with source + page metadata
   |
   v
RecursiveCharacterTextSplitter
                       1000-character chunks with overlap,
                       page metadata preserved via split_documents
   |
   v
HuggingFaceEmbeddings  sentence-transformers/all-MiniLM-L6-v2 (384-dim)
   |
   v
FAISS index            saved locally, reloaded for every question
   |
   v
Question -> top-4 chunks by L2 distance
   |
   v
Threshold check        best score above 1.48 -> refuse, LLM not called
   |
   v
ChatPromptTemplate + ChatOllama (llama3.1:8b, temperature 0)
   |
   v
Answer with [Source: file, Page N] citation
```

## Tech Stack

| Part | Tool |
|---|---|
| PDF loading | LangChain `PyPDFLoader` (pypdf) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via langchain-huggingface |
| Vector store | FAISS (faiss-cpu) via LangChain |
| LLM | Ollama `llama3.1:8b` via langchain-ollama, temperature 0 |
| Prompt / chain | `ChatPromptTemplate` + LCEL (`prompt \| llm \| StrOutputParser`) |
| UI | Streamlit |

## Setup

Requirements: Python 3.12 and [Ollama](https://ollama.com) installed.

1. Clone the repository and enter the folder:

   ```bash
   git clone https://github.com/gourav-shaw/PDF_Chatbot.git
   cd rag-pdf-chatbot
   ```

2. Create a virtual environment with Python 3.12:

   ```bash
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   ```

   On Linux/macOS: `python3.12 -m venv .venv && source .venv/bin/activate`

3. Install the Python packages:

   ```bash
   pip install -r requirements.txt
   ```

   Note: `torch` is listed in `requirements.txt` because sentence-transformers needs it. If pip installs a large CUDA build and you only need CPU, install the CPU build of torch first from the PyTorch website, then run the command above.

4. Download the local LLM:

   ```bash
   ollama pull llama3.1:8b
   ```

   The embedding model (`all-MiniLM-L6-v2`) downloads automatically on first run.

## Run

Make sure Ollama is running, then:

```bash
streamlit run app.py
```

Upload one or more PDFs in the sidebar, click **Process**, wait for the ready message, and start asking questions.

## Evaluation

Retrieval was evaluated on the author's course PDFs with 7 in-document questions and 3 out-of-document questions, checking the rank and FAISS L2 score of the best retrieved chunk (smaller score = closer match).

- In-document questions: correct chunk at **rank 1 for all 7**, top scores **0.593-1.338**
- Out-of-document questions: top scores **1.624-1.808**

The similarity threshold **1.48** is the midpoint of the gap between the worst correct score (1.338) and the best incorrect score (1.624). Questions whose best chunk scores above 1.48 are refused without calling the LLM. The threshold is specific to this embedding model, chunk size, and document set; re-measure it if you change any of those.

## Project Structure

```text
app.py              Streamlit UI: upload, process, chat, sources, reset
config.py           Models, chunk size/overlap, threshold, paths
pdf_loader.py       Loads every PDF in data/ page by page
chunker.py          Splits pages into overlapping chunks with metadata
embedder.py         Builds the HuggingFace embedding model
vector_store.py     Builds, saves, and loads the FAISS index
retrieval_test.py   Retrieval function returning rank/page/source/score
llm.py              ChatOllama setup
rag_pipeline.py     Threshold check, prompt, LCEL chain, answer function
requirements.txt
data/               Uploaded PDFs (gitignored)
storage/            Saved FAISS index (gitignored)
```

## Limitations

- **Scanned PDFs are not supported.** The loader reads embedded text only; image-only PDFs need OCR, which is not implemented yet.
- **Uploads accumulate.** Processing indexes every PDF currently in `data/`; older PDFs stay in the index until removed from that folder manually.
- **No follow-up memory.** Each question is answered independently; the chatbot does not rewrite follow-up questions using chat history.
- **Threshold is corpus-specific.** The 1.48 cutoff was measured on one document set and may need re-tuning for very different documents.
- **Local LLM quality.** Answers come from a local 8B model, so wording quality is below large cloud models, in exchange for zero cost and full privacy.

## Troubleshooting

- **"Ollama is not running"** - Start Ollama and make sure `ollama list` shows `llama3.1:8b`. The app connects to `http://localhost:11434` explicitly; if you set `OLLAMA_HOST=0.0.0.0:11434` for Docker, keep the explicit client `base_url`, because `0.0.0.0` is a bind address, not a connect address.
- **Embedding error on a large book PDF** - Some PDFs contain broken Unicode characters (lone surrogates) that crash the tokenizer. The app sanitizes chunk text with UTF-8 encode-ignore before embedding.
- **Answers from an old PDF** - The index is rebuilt only when you click Process, and it includes everything in `data/`. Remove unwanted PDFs from `data/` and process again.
- **Slow first answer** - The embedding model and Ollama model load on first use; later questions are faster.

## Author

Built by Gourav Shaw as a hands-on RAG project after completing a college RAG course. The full pipeline - loading, chunking, embeddings, FAISS retrieval, threshold tuning, prompt design, and the Streamlit UI - was implemented and evaluated step by step.
