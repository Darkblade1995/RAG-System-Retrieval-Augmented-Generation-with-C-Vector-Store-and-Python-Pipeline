
 
from math import sqrt
from config import TOP_K
 

MIN_RELEVANCE_SCORE = 0.4
 
 

 
def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Calcula la similitud coseno entre dos vectores."""
    dot    = sum(x * y for x, y in zip(a, b))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
 
 
def retrieve_top_k(
    query_embedding: list[float],
    all_chunks: list[dict],
    k: int = TOP_K
) -> list[dict]:
    """
    FASE 1 — RETRIEVAL
    Calcula la similitud coseno entre el embedding del query y cada chunk,
    y devuelve los k más relevantes ordenados de mayor a menor score.
 
    El score que ves en consola (ej: 0.6862) ES el valor de cosine_similarity.
    Score alto → el chunk probablemente tiene la respuesta.
    Score bajo → el sistema no encontró nada relevante.
    """
    scored = [
        {**chunk, "score": cosine_similarity(chunk["embedding"], query_embedding)}
        for chunk in all_chunks
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]
 
 
def is_relevant(top_chunks: list[dict], threshold: float = MIN_RELEVANCE_SCORE) -> bool:
    """
    Verifica si el mejor chunk supera el umbral mínimo de relevancia.
 
    Si todos los scores son bajos (< 0.4), significa que el índice
    no tiene información sobre la pregunta. Advertir al usuario antes
    de llamar al LLM evita respuestas vacías y ahorra llamadas a la API.
 
    Retorna True si la pregunta probablemente está en el documento,
    False si probablemente no lo está.
    """
    if not top_chunks:
        return False
    return top_chunks[0]["score"] >= threshold