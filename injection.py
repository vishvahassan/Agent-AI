from langchain_ollama import ChatOllama
from langgraph.store.memory import InMemoryStore

llm = ChatOllama(
    model = "llama3.2",
    temperature = 0
)

store = InMemoryStore()

store.put(
    ("user1",),
    "profile",
    {
        "name": "vishva",
        "skills" : ["python","langhain","RAG"]
    }
)

question = "what Technologies I am learning"

memory = store.get(
    ("user1",),
    "profile"
)

print("retreived memory")
print(memory.value)

memory_context = str(memory.value)  

prompt = f"""
You are an AI assistant.

Here is the user's stored memory:

{memory_context}

User question:
{question}

IMPORTANT:
Use the stored memory above to answer the question.
Do not say you don't have memory.

Answer:
"""

response = llm.invoke(prompt)

print("\nAI")
print(response.content)