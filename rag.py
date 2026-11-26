from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser


llm = OllamaLLM(model = "llama3.2")

prompt =ChatPromptTemplate.from_template("""
Give information about Python.

Return ONLY valid JSON.

Format:
{{
    "name": "Python",
    "use": "..."
}}
""")

parser = JsonOutputParser()

chain = prompt | llm | parser

result = chain.invoke({"input": " "})

print(result)