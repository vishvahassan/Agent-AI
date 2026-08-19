from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver


llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


checkpointer = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[],
    checkpointer=checkpointer
)

config_user1 = {
    "configurable": {
        "thread_id": "user1"
    }
}

config_user2 = {
    "configurable": {
        "thread_id": "user2"
    }
}


response1 = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "My name is Vishva"
            }
        ]
    },
    config=config_user1
)

print("User1 First:", response1["messages"][-1].content)


response2 = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "My name is Arun"
            }
        ]
    },
    config=config_user2
)

print("User2 First:", response2["messages"][-1].content)


response3 = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What is my name?"
            }
        ]
    },
    config=config_user1
)

print("User1 Second:", response3["messages"][-1].content)


response4 = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What is my name?"
            }
        ]
    },
    config=config_user2
)

print("User2 Second:", response4["messages"][-1].content)