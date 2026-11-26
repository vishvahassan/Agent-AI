
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    collection_name="metadata",
    embedding_function=embeddings
)

documents = [
    "Vishva built a LLM chatbot.",
    "Vishva created a football website.",
    "Vishva worked on a Python project."
]

metadata = [
    {"type": "AI", "year":2026},
    {"type": "web", "year":2026},
    {"type": "python", "year":2025}
]

vector_store.add_texts(
    documents,
    metadatas = metadata
)

question = "What project did Vishva build?"

results = vector_store.similarity_search(
    question,
    k=3,
    filter={"type": "Web"}
)

for doc in results:
    print("TEXT:")
    print(doc.page_content)

    print("METADATA:")
    print(doc.metadata)

    print("----------------")