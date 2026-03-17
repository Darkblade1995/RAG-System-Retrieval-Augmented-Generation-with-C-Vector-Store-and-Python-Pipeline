RAG System — Retrieval-Augmented Generation with C++ Vector Store and Python Pipeline
A production-inspired Retrieval-Augmented Generation system built from first principles, combining a high-performance C++ binary vector store with a modular Python pipeline featuring real semantic embeddings and LLM-powered generation via Groq's free API.

Full tutorial (Spanish) → Programando con Lucho


Architecture Overview
                        ┌─────────────────────────────────────┐
                        │         INDEXING PIPELINE            │
                        │                                      │
  vector_db.bin ──────► │  read_vector_db()                    │
                        │    └─ struct.unpack (C++ interop)    │
  sample.pdf ─────────► │  extract_text() + chunk_text()       │
                        │    └─ 80-word chunks, 15-word overlap │
                        │                                      │
                        │  SentenceTransformer.encode()        │
                        │    └─ 384-dimensional embeddings     │
                        └──────────────┬──────────────────────┘
                                       │ Unified vector index (55 chunks)
                        ┌──────────────▼──────────────────────┐
                        │         RETRIEVAL — PHASE 1          │
                        │                                      │
  User query ─────────► │  embed(query) → cosine_similarity()  │
                        │    └─ Linear scan O(n)               │
                        │  retrieve_top_k() → ranked chunks    │
                        │  is_relevant() → score threshold     │
                        └──────────────┬──────────────────────┘
                                       │ Top-K chunks + conversation history
                        ┌──────────────▼──────────────────────┐
                        │         GENERATION — PHASE 2         │
                        │                                      │
                        │  SYSTEM_PROMPT + CONTEXT_TEMPLATE    │
                        │  Groq API — LLaMA 3.3 70B            │
                        │  Multi-turn conversation history     │
                        └──────────────┬──────────────────────┘
                                       │
                              Grounded natural language response

Technical Stack
LayerTechnologyDetailsVector StoreC++ (g++)Binary serialization with fwrite/freadEmbeddingssentence-transformersall-MiniLM-L6-v2 — 384 dimensionsSimilarity SearchPython (stdlib)Cosine similarity, linear scan O(n)PDF ExtractionpypdfSuccessor to deprecated PyPDF2LLM GenerationGroq APILLaMA 3.3 70B — free tierEnvironmentpython-dotenv.env-based secrets management

Project Structure
RAG-VectoresTutorial/
├── cpp/
│   ├── vector_db.cpp       ← Binary vector store: serialization & deserialization
│   └── vector_db.bin       ← Generated binary index (15 chunks, 3-dim placeholders)
├── python/
│   ├── rag_demo.py         ← Entrypoint — orchestrates the full pipeline (3 lines)
│   ├── config.py           ← Centralized configuration constants
│   ├── prompts.py          ← SYSTEM_PROMPT and CONTEXT_TEMPLATE definitions
│   ├── vector_store.py     ← Binary reader, PDF extractor, chunker, embedder
│   ├── retrieval.py        ← Cosine similarity, top-K retrieval, relevance check
│   ├── generation.py       ← Groq client, prompt assembly, conversation history
│   └── menu.py             ← Interactive console interface
├── data/
│   └── sample.pdf          ← Source document for indexing
├── .env                    ← Secret keys — never commit ⚠️
├── .env.example            ← Environment variable template
├── .gitignore
└── test_rag.py             ← Unit-style debug tests (5 modules)
Design Pattern: Single Responsibility
Each module owns exactly one concern. generation.py knows nothing about embeddings. retrieval.py knows nothing about the LLM. rag_demo.py is a pure orchestrator:
pythonembedder   = build_embedder()
all_chunks = build_index(embedder)
run_menu(all_chunks, embedder)

C++ Vector Store
The binary store serializes each VectorEntry using a fixed-width format readable by Python's struct module — no shared libraries, no serialization framework:
Per entry layout:
  [4 bytes  : int32  → chunk id       ]
  [4 bytes  : int32  → embedding dim  ]
  [dim × 4  : float[] → embedding     ]
  [4 bytes  : int32  → text length    ]
  [text_len : char[] → UTF-8 text     ]
Why binary over JSON?
384 floats as JSON: [0.231, 0.114, ...] — verbose, slow to parse.
384 floats as binary: 384 × 4 = 1536 bytes — compact, zero-overhead reads.
Note on embeddings: The C++ store writes 3-dimensional placeholder embeddings. Python re-embeds the raw text at index-build time using sentence-transformers, ensuring all vectors live in the same 384-dimensional space for valid cosine similarity comparisons.

Semantic Search — Cosine Similarity
Implemented from scratch for pedagogical transparency:
pythondef cosine_similarity(a: list[float], b: list[float]) -> float:
    dot    = sum(x * y for x, y in zip(a, b))      # dot product
    norm_a = sqrt(sum(x * x for x in a))            # L2 norm of a
    norm_b = sqrt(sum(x * x for x in b))            # L2 norm of b
    return dot / (norm_a * norm_b)                  # cosine of angle θ
Score interpretation:
Score rangeMeaning0.70 – 1.00Highly relevant — strong semantic overlap0.50 – 0.69Moderately relevant0.40 – 0.49Weakly related< 0.40No meaningful relation — system warns before calling LLM
Production note: This O(n) linear scan works for ~hundreds of chunks. At scale, replace with approximate nearest neighbor indexes — FAISS (HNSW), Qdrant, or Weaviate.

Chunking Strategy
pythondef chunk_text(text, chunk_size=80, overlap=15):
Fixed-size word chunking with a 15-word overlap window. Overlap prevents context loss at chunk boundaries — the tail of chunk N shares words with the head of chunk N+1, preserving continuity for semantically dense passages.
Production note: Consider sentence-aware or paragraph-aware chunking for documents with strong structural semantics.

Conversation History
generation.py maintains a multi-turn conversation history passed to the Groq API on each request:
pythonmessages = [{"role": "system", "content": SYSTEM_PROMPT}]
messages.extend(history)          # previous turns
messages.append({"role": "user", "content": user_prompt})
This enables follow-up questions with implicit references — "What about his family?" after asking about Tiberius resolves correctly because the model has access to prior turns.

Prerequisites
C++ Compiler (Windows — MSYS2)
powershell# 1. Download installer from https://msys2.org and run it
# 2. In the MSYS2 terminal:
pacman -S mingw-w64-x86_64-gcc

# 3. Add to Windows PATH: C:\msys64\mingw64\bin
# 4. Verify:
g++ --version
Python
Download from python.org/downloads. During installation, check "Add Python to PATH".

Setup
1. Build the C++ vector store
powershellcd cpp
g++ -o vector_db vector_db.cpp
.\vector_db.exe
# Output: vector_db.bin — 15 chunks indexed
2. Install Python dependencies
powershellpip install pypdf sentence-transformers groq python-dotenv
3. Configure Groq API key (free tier)
Get your key at console.groq.com → API Keys → Create API Key
powershellcp .env.example .env
# Edit .env:
# GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
4. Add your source PDF
data/sample.pdf
5. Run module tests
powershellcd python
python test_rag.py
# Expected: 5/5 ✅
6. Launch the system
powershellpython rag_demo.py

Configuration
All parameters centralized in python/config.py:
ParameterDefaultDescriptionEMBEDDING_MODELall-MiniLM-L6-v2Sentence transformer model (384 dims)CHUNK_SIZE80Words per chunkCHUNK_OVERLAP15Overlap window between consecutive chunksTOP_K5Chunks injected into the LLM contextPDF_CHUNK_LIMIT40Maximum chunks indexed from PDFMIN_RELEVANCE_SCORE0.4Score threshold for relevance warningGROQ_MODELllama-3.3-70b-versatileGeneration model

Production Comparison
This implementationProduction equivalentBinary .bin filePinecone, Qdrant, Weaviate, MilvusLinear cosine scan O(n)HNSW / IVF indexes — sub-millisecond at scale384-dim embeddingstext-embedding-ada-002 (1536d), e5-large (1024d)3-dim C++ placeholdersONNX Runtime in C++ for real embeddingsWord-based chunkingSemantic / sentence-aware chunkingSingle .env configSecrets manager (AWS Secrets Manager, Vault)
The core concepts — embed, retrieve, augment, generate — are identical at any scale.

Author
Luis Fernando Agamez Atehortua — Software Engineer