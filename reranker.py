from sentence_transformers import CrossEncoder

query = "What is RAG?"

documents = [
    "RAG combines retrieval with generation to provide grounded answers.",
    "Python is a programming language.",
    "RAG retrieves relevant documents before generating an answer.",
    "Football is a popular sport.",
    "RAG can help reduce hallucinations by providing external context."
]

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

pairs = [
    (query, document)

    for document in documents
         
]

scores = reranker.predict(pairs)

ranked = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True,
)

for document, score in ranked[:3]:
    print(f"{score:.4f}: {document}")