
 
from config import TOP_K
from vector_store import embed
from retrieval import retrieve_top_k, is_relevant
from generation import generate_answer
from sentence_transformers import SentenceTransformer
 
 
EJEMPLO_QUERIES = [
    "¿Quién fue Tiberio?",
    "¿Cuál fue el papel de Tiberio en el Imperio Romano?",
    "¿Cómo fue la relación de Tiberio con el Senado?",
    "¿Cómo fue la muerte de Tiberio?",
    "Escribir mi propia pregunta",
]
 
 
def run_menu(all_chunks: list[dict], embedder: SentenceTransformer) -> None:
    """
    Bucle principal de la consola. Muestra el menú, procesa
    la opción del usuario y ejecuta el pipeline RAG completo
    (Fase 1 + Fase 2) por cada pregunta.
 
    Incluye:
      - Score mínimo: advierte si la pregunta no está en el documento
      - Historial: el LLM recuerda las preguntas anteriores de la sesión
    """
    history = []  
 
    print("=" * 60)
    print("  🏛️  RAG DEMO — Consulta sobre el documento cargado")
    print("=" * 60)
 
    while True:
        
        print("\n📋 Selecciona una pregunta o escribe la tuya:\n")
        for i, q in enumerate(EJEMPLO_QUERIES, 1):
            print(f"  [{i}] {q}")
        print("  [0] Salir\n")
 
        opcion = input("👉 Opción: ").strip()
 
        
        if opcion == "0":
            print("\n👋 ¡Hasta luego!\n")
            break
 
       
        if not opcion.isdigit() or not (1 <= int(opcion) <= len(EJEMPLO_QUERIES)):
            print("⚠️  Opción no válida, intenta de nuevo.")
            continue
 
        opcion = int(opcion)
 
       
        if opcion == len(EJEMPLO_QUERIES):
            query = input("\n✏️  Escribe tu pregunta: ").strip()
            if not query:
                print("⚠️  La pregunta no puede estar vacía.")
                continue
        else:
            query = EJEMPLO_QUERIES[opcion - 1]
 
        print(f"\n🔍 Query: {query}\n")
 
       
        query_embedding = embed(embedder, [query])[0]
        top_chunks      = retrieve_top_k(query_embedding, all_chunks, k=TOP_K)
 
        print(f" Top {TOP_K} chunks más relevantes:")
        for i, chunk in enumerate(top_chunks):
            fuente = chunk.get("source", "?")
            print(f"  [{i+1}] score={chunk['score']:.4f} | [{fuente}] {chunk['text'][:80]}...")
        print()
 
       
        if not is_relevant(top_chunks):
            print("⚠️  Score bajo — la pregunta probablemente no está en el documento.")
            print("   La respuesta puede ser imprecisa.\n")
 
       
        print(" Generando respuesta con Groq (LLaMA 3.3 70B)...\n")
        answer = generate_answer(query, top_chunks, history=history)
 
        print("=" * 60)
        print("RESPUESTA FINAL:")
        print("=" * 60)
        print(answer)
        print("=" * 60)
 

        history.append({"role": "user",      "content": query})
        history.append({"role": "assistant", "content": answer})