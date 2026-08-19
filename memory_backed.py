from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

store.put(
    ("user1",),
    "profile",
    {
        "name": "vishva"
    }
)

store.put(
    ("user1",),
    "preference",
    {
        "language": "English"
    }
)

store.put(
    ("user1",),
    "skills",
    {
        "skills" : ["python","langchain"]
    }
)

results = store.search(("user1",))

for memory in results:
    print("key:",memory.key)
    print("value:",memory.value)
    print("name:",memory.namespace)