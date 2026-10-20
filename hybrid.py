from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

documents = [
    "RunnablePassthrough passes the original input through a chain.",
    "LCEL allows developers to compose LangChain components.",
    "RAG retrieves relevant documents and gives them to an LLM.",
    "Python is a programming language."
]

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

vectore_store = Chroma(
    collection_name = "Hybrid-demo",
    embedding_function= embeddings
)

vectore_store.add_texts(documents)

vectore_retriever = vectore_store.as_retriever(
    search_kwargs = {"k":3}
)

bm25_retriever = BM25Retriever.from_texts(
    documents
)

bm25_retriever.k = 3


query = "How do I pass the original input through an LCEL chain?"

bm25_result = bm25_retriever.invoke(query) 

print("----BM25 Result----") 

for document in bm25_result:
    print(document.page_content)
    print("----------")

vector_result = vectore_retriever.invoke(query)

print("\n----vectorResult----")

for document in vector_result:
    print(document.page_content)
    print("-----------")