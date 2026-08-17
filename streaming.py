from langchain_ollama import OllamaLLM

llm = OllamaLLM(model = "llama3.2")

question = "Explain python simple english"

for chunk in llm.stream(question):
    print(chunk, end="", flush = True)


    