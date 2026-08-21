from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectore_store = Chroma(
    collection_name = "test",
    embedding_function= embeddings
)

documents = [
    "Vishva is learning Python and LangChain.",
    "Vishva is learning RAG and Generative AI.",
    "Vishva enjoys playing football."
]

vectore_store.add_texts(documents)

question = "what technologies is vishva learning?"

result = vectore_store.similarity_search_with_score(
    question,
    k=2
)

for document,distance in result:

       
    print("TEXT")
    print(document.page_content)

    print("DISTANCE")
    print(distance)

    print("-------------")
