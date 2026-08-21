from langchain_ollama import ChatOllama

llm = ChatOllama(
    model = "llama3.2",
    temperature = 0
)

question = "why do we use it?"

prompt = f"""
Rewrite the user's question into a clear search query
for a RAG retriever.

Conversation context:
User asked about MMR in RAG.

User question:
{question}

Return only the rewritten search query.
"""

response = llm.invoke(prompt)

search_query = response.content

print("original quesiton")
print(question)

print("\nsearch_query")
print(search_query)