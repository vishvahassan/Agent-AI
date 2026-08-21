from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = OllamaEmbeddings(
    model = "nomic-embed-text"
)

texts = [
    "python is a programming language",
    "dog are loyal animals",
    "machine learning is a part of AI"

]

db = Chroma.from_texts(
    texts,
    embedding = embeddings
)
query  = "what is python ?"

result = db.similarity_search(query)

for i in result:
    print(i.page_content)