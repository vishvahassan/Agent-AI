from langchain_core.tools import tool
from langchain_ollama import ChatOllama


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

llm_with_tools = llm.bind_tools([add])


# 1. User question
response = llm_with_tools.invoke(
    "What is 25 + 35?"
)

print("Tool Calls:")
print(response.tool_calls)


# 2. Get tool call information
tool_call = response.tool_calls[0]

tool_name = tool_call["name"]
tool_args = tool_call["args"]

print("Tool Name:", tool_name)
print("Tool Args:", tool_args)


# 3. Execute the tool
result = add.invoke(tool_args)

print("Tool Result:", result)