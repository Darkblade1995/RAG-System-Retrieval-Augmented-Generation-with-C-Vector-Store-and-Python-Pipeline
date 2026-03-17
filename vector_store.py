import os
import struct
import logging
 
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
 
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
 
from config import (
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    PDF_CHUNK_LIMIT,
    CPP_BIN_PATH,
    PDF_PATH,
)
 
 
 
def build_embedder() -> SentenceTransformer:
    """Carga el modelo de embeddings una sola vez para reutilizarlo."""
    print(f"⏳ Cargando modelo de embeddings '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("✅ Modelo listo.\n")
    return model
 
 
def embed(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """Genera embeddings para una lista de textos. Devuelve lista de vectores."""
    vectors = model.encode(texts, show_progress_bar=False)
    return [v.tolist() for v in vectors]
 
 
 
def read_vector_db(filename: str) -> list[dict]:
    """
    Lee una base de vectores escrita por el programa C++.
    Devuelve una lista de dicts: {id, embedding, text}
    """
    vector_db = []
    if not os.path.exists(filename):
        print(f"⚠️  Archivo {filename} no encontrado. Se usará solo el PDF.")
        return vector_db
 
    with open(filename, "rb") as f:
        while True:
            id_bytes = f.read(4)
            if not id_bytes:
                break
 
            chunk_id  = struct.unpack('i', id_bytes)[0]
            dim       = struct.unpack('i', f.read(4))[0]
            embedding = list(struct.unpack('f' * dim, f.read(4 * dim)))
            text_len  = struct.unpack('i', f.read(4))[0]
            text      = f.read(text_len).decode('utf-8')
 
            vector_db.append({"id": chunk_id, "embedding": embedding, "text": text})
 
    return vector_db
 
 

 
def extract_text_from_pdf(pdf_path: str) -> str:

    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + " "
    return text
 
 
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:

    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks
 
 
 
def build_index(embedder: SentenceTransformer) -> list[dict]:
    """
    Orquesta la construcción del índice completo:
      1. Lee chunks del backend C++ y re-embeddea su texto
      2. Lee y chunkea el PDF
      3. Combina ambas fuentes en un solo índice
    """
    all_chunks = []
 
   
    cpp_chunks = read_vector_db(CPP_BIN_PATH)
    if cpp_chunks:
 
        print(f" {len(cpp_chunks)} chunks cargados desde el backend C++. Re-embeddiendo...")
        cpp_texts = [c["text"] for c in cpp_chunks]
        cpp_embeddings = embed(embedder, cpp_texts)
        for chunk, emb in zip(cpp_chunks, cpp_embeddings):
            chunk["embedding"] = emb
            chunk["source"]    = "cpp"
        print(f" Chunks C++ listos.\n")
        all_chunks.extend(cpp_chunks)
 
    
    if os.path.exists(PDF_PATH):
        print(f" Leyendo PDF: {PDF_PATH}")
        pdf_text       = extract_text_from_pdf(PDF_PATH)
        pdf_texts      = chunk_text(pdf_text)[:PDF_CHUNK_LIMIT]
        print(f"   → {len(pdf_texts)} chunks generados. Calculando embeddings...")
        pdf_embeddings = embed(embedder, pdf_texts)
        for idx, (text, emb) in enumerate(zip(pdf_texts, pdf_embeddings)):
            all_chunks.append({
                "id":        idx + 1000,  
                "embedding": emb,
                "text":      text,
                "source":    "pdf",
            })
        print(f" PDF indexado.\n")
    else:
        print(f"  PDF no encontrado en {PDF_PATH}. Continuando sin él.\n")
 
    print(f"  Total de chunks en el índice: {len(all_chunks)}\n")
    return all_chunks