from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model = "llama3.2",
    temperature = 0
)

loader = PyPDFLoader("vishva.resume.pdf")

documents = loader.load()

print("pages:",len(documents))

text_splitter  = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)

chunks = text_splitter.split_documents(documents)
print("chunks:",chunks)

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents = chunks,
    embedding = embeddings,
    collection_name = "resume"
)

question = "what programming technologies does vishva know?"

results = vector_store.similarity_search(
    question,
    k=3
)

context = "\n\n".join(
    documents.page_content
    for documents in results
)

print("context relevant")
print(context)

prompt = f"""
You are an AI assistant.

Answer the question using ONLY the information
provided in the context below.

Context:
{context}

Question:
{question}

Answer:
"""

response = llm.invoke(prompt)

print("\nAI")
print(response.content)