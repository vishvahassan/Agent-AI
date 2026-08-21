from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("vishva.resume.pdf")

documents = loader.load()

print("Number of pages:",len(documents))

print("\nFirst page:")
print(documents[0].page_content)

print("\nMetadata")
print(documents[0].metadata)