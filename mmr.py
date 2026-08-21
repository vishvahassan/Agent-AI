from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

vectore_store = Chroma(
    collection_name= "mmr_test",
    embedding_function=embeddings
)

documents = [
    "Vishva scored two goals in a football match.",
    "Vishva scored three goals in another football match.",
    "Vishva scored a goal against Argentina.",
    "Vishva scored a goal against Portugal.",
    "Vishva is learning Python.",
    "Vishva is learning RAG."
]

vectore_store.add_texts(documents)

question = "What are Vishva's football achievements?"

result = vectore_store.max_marginal_relevance_search(
    question,
    k=3,
    fetch_k=6
)

for doc in result:
    print(doc.page_content)
    print("----------")