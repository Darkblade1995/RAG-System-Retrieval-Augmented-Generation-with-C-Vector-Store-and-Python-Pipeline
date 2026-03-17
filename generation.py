
 
from groq import Groq
from config import GROQ_MODEL
from prompts import SYSTEM_PROMPT, CONTEXT_TEMPLATE
 
 
def generate_answer(
    query: str,
    context_chunks: list[dict],
    history: list[dict] | None = None
) -> str:

    
    context_block = "\n\n".join(
        f"[Fragmento {i+1}]:\n{chunk['text']}"
        for i, chunk in enumerate(context_chunks)
    )
 
    
    user_prompt = CONTEXT_TEMPLATE.format(
        context=context_block,
        query=query
    )
 
    client = Groq()  
 

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
 
    if history:
        messages.extend(history) 
 
    messages.append({"role": "user", "content": user_prompt})
 
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=512,
        messages=messages,
    )
 
    return response.choices[0].message.content