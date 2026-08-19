from langchain_ollama import ChatOllama
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel
from typing import List


# --------------------------------
# 1. Schemas
# --------------------------------

class UserMemory(BaseModel):
    name: str
    skills: List[str]


class NewMemory(BaseModel):
    skills: List[str]


# --------------------------------
# 2. LLM
# --------------------------------

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# --------------------------------
# 3. Structured LLMs
# --------------------------------

memory_llm = llm.with_structured_output(UserMemory)

new_memory_llm = llm.with_structured_output(NewMemory)


# --------------------------------
# 4. Memory Store
# --------------------------------

store = InMemoryStore()


# --------------------------------
# 5. First conversation
# --------------------------------

message = """
My name is Vishva.
I am learning Python and LangChain.
"""

result = memory_llm.invoke(message)

print("Initial Extracted Memory:")
print(result)


# --------------------------------
# 6. Store initial memory
# --------------------------------

store.put(
    ("user1",),
    "profile",
    {
        "name": result.name,
        "skills": result.skills
    }
)


# --------------------------------
# 7. New conversation
# --------------------------------


new_message = """
Extract the new technologies the user is learning.

User message:
I am also learning RAG.

Rules:
- Keep each technology as one complete name.
- Do not split names into individual characters.
- Return only actual technologies.
"""



# --------------------------------
# 8. Extract NEW memory automatically
# --------------------------------

new_result = new_memory_llm.invoke(new_message)

print("\nNew Extracted Memory:")
print(new_result)


# --------------------------------
# 9. Get existing memory
# --------------------------------

existing = store.get(
    ("user1",),
    "profile"
)

old_skills = existing.value["skills"]


# --------------------------------
# 10. Merge new skills
# --------------------------------

for skill in new_result.skills:

    if skill not in old_skills:
        old_skills.append(skill)


# --------------------------------
# 11. Update memory
# --------------------------------

store.put(
    ("user1",),
    "profile",
    {
        "name": existing.value["name"],
        "skills": old_skills
    }
)


# --------------------------------
# 12. Get final memory
# --------------------------------

final_memory = store.get(
    ("user1",),
    "profile"
)

print("\nFinal Memory:")
print(final_memory.value)