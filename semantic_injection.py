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
        "embed" : embeddings,
        "dims" : 384
    }
)

store.put(
    ("user1",),
    "skills",
    {
        "text": "I am learning python,Langchain and RAG"
    }
)

store.put(
    ("user1",),
    "profile",
    {
        "text": "my name is vishvahassan"
    }
)

store.put(
    ("user1",),
    "preference",
    {
        "text": "I prefer explaination in English"
    }
)

question = "What technologies I am learning"

result = store.search(
    ("user1",),
    query = question
)

relevant_memories = []

for memory in result:

    if memory.score > 0.1:
        relevant_memories.append(memory.value["text"])

print("Relevant Memories:")
print(relevant_memories)



memory_context = "\n".join(relevant_memories)

prompt = f"""
You are an AI assistant.

Relevant memory about the user:
{memory_context}

User question:
{question}

Answer using the relevant memory.
"""


# 10. LLM
response = llm.invoke(prompt)


print("\nAI:")
print(response.content)