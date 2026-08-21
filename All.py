from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


llm = ChatOllama(
    model = "llama3.2",
    temperature = 0
)

loader = PyPDFLoader("vishva.resume.pdf")

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)

chunks = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model = "sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents = chunks,
    embedding = embeddings,
    collection_name = "resume"
)

retriever = vector_store.as_retriever(
    search_kwargs = {"k":2}
)

prompt = ChatPromptTemplate.from_template("""
you are an AI assistant

Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

Answer:
"""

)

def format_docs(docs):
    return "\n\n".join(
        docs.page_content
        for doc in docs
    )

rag_chain = (
    {
        "context": retriever | format_docs,
        "question":RunnablePassthrough()
    }
    |prompt
    |llm
)

question = "What programming technologies does Vishva know?"

response = rag_chain.invoke(question)

print("AI")
print(response.content)