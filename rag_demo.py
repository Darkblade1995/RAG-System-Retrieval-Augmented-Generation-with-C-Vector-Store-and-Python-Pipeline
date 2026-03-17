
 
from dotenv import load_dotenv
load_dotenv()   
 
from vector_store import build_embedder, build_index
from menu import run_menu
 
 
if __name__ == "__main__":
    
    embedder = build_embedder()
 
     
    all_chunks = build_index(embedder)
 
     
    run_menu(all_chunks, embedder)