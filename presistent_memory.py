import sqlite3
from typing import Annotated

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph,START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver 
from typing_extensions import TypedDict


llm = ChatOllama(
    model = "llama3.2",
    temperature = 0
)

#state
class ChatState(TypedDict):
    messages: Annotated[list,add_messages]

#chatnot NODE
def chatbot(state: ChatState):

    response = llm.invoke(state["messages"])

    return {
        "messages":[response]
    }
#sqlitedb

connection = sqlite3.connect(
    "chat_memory.db",
    check_same_thread=False
)  

memory =SqliteSaver(connection)

#Graph

builder = StateGraph(ChatState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")

graph = builder.compile(
    checkpointer=memory
)

#Thread id

config = {
    "configurable":{
        "thread_id":"vishva_chat"
    }
}


print("--------------------------")
print("     Persistent Memory Chatbot")
print("--------------------------")
print("Type 'exit' to quit.\n")


while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    result = graph.invoke(
        {
            "messages": [
                ("user", user_input)
            ]
        },
        config
    )

    response = result["messages"][-1]

    print("Bot:", response.content)