from langchain_ollama import ChatOllama
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

model = ChatOllama(
    model="llama3.2",
    temperature=0
)

store = {}


def get_session_history(session_id: str):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


chat = RunnableWithMessageHistory(
    model,
    get_session_history
)


# USER 1
chat.invoke(
    "My name is Vishva",
    config={"configurable": {"session_id": "user1"}}
)

print(
    chat.invoke(
        "What is my name?",
        config={"configurable": {"session_id": "user1"}}
    ).content
)


# USER 2
print(
    chat.invoke(
        "What is my name?",
        config={"configurable": {"session_id": "user2"}}
    ).content
)