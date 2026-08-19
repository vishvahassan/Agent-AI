from langchain_ollama import ChatOllama
from langgraph.store.memory import InMemoryStore
from langchain_huggingface import HuggingFaceEmbeddings

llm = ChatOllama(
   model = "llama3.2",
   temperature = 0
)
embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

store = InMemoryStore(
    index = {
        "embed": embeddings,
        "dims": 384,
    }
)

store.put(
    ("user1",),
    "skills",
    {
        "skills": "I am learning python and langchain"
    }
)

store.put(
    ("user1",),
    "profile",
    {
        "name": "vishvahassan"
    }
)

question = "what technologies I am learning"

results = store.search(
    ("user1",),
    query = question
)

relevant_memories = []

for memory in results:

    if memory.score > 0.1:
        
        relevant_memories.append (

            str(memory.value)
        )
print("relavant_memories")
print(relevant_memories)        


memory_context = "\n".join(relevant_memories)

prompt = f"""
you're an AI assistant

Relevant memory about the user:
{memory_context}

user question:
{question}

Answer using the relevant user information

"""

response = llm.invoke(prompt)

print("\nAI")
print(response.content)