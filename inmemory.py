from langchain_ollama import ChatOllama
from langgraph.store.memory import InMemoryStore


llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

store = InMemoryStore()


# =========================
# USER 1 MEMORY
# =========================

store.put(
    ("user1",),
    "user_info",
    {
        "name": "Vishva"
    }
)


# =========================
# USER 2 MEMORY
# =========================

store.put(
    ("user2",),
    "user_info",
    {
        "name": "Arun"
    }
)


# =========================
# RETRIEVE USER 1
# =========================

memory_user1 = store.get(
    ("user1",),
    "user_info"
)

print("User1 memory:")
print(memory_user1.value)


# =========================
# RETRIEVE USER 2
# =========================

memory_user2 = store.get(
    ("user2",),
    "user_info"
)

print("\nUser2 memory:")
print(memory_user2.value)