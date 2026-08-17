from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent

@tool

def add(a: int,b: int)-> int:
    """Add a numbers"""
    return a + b

def multiply(a: int,b: int)-> int:
    """Multiply two numbers"""
    return a * b

llm =ChatOllama(
    model = "llama3.2",
    temperature = 0
)

agent = create_agent(
    model = llm,
    tools = [add,multiply] 
)

response = agent.invoke({
    "messages":[
        {
            "role" : "user",
            "content": "First add 10 and 20 , then multiply  the result by 5"
        }
    ]
}

)

print(response)