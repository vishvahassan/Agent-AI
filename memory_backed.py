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

profile = store.get(("user1",),"profile")
preference = store.get(("user1",),"preference")
skills = store.get(("user1",),"skills")

print(profile.value)
print(preference.value)
print(skills.value)
