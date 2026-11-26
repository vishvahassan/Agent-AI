from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

llm = ChatOllama(
    model = "llama3.2",
    temperature = 0
)

checkpointer = InMemorySaver()

agent = create_agent(           
    tools = [],
    checkpointer = checkpointer
)

config_user1 = {
    "configurable":{
        "thread_id":"user1"
    }
}

config_user2 = {
    "configurable":{
        "thread_id":"user2"
    }
}

response1 = agent.invoke(
    {
        "messages":[
            {
                "role": "user1",
                "content": "my name is vishva"
            }
        ]
    },
    config=config_user1
)

print("user1_first:", response1["messages"][-1].content)

response2 = agent.invoke(
    {
        "messages":[
            {
                "role": "user1",
                "content": "my name is vishnu"
            }
        ]
    }
)
print("user_second:", response2["messages"][-1].content)