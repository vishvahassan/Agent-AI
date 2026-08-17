from langchain_core.chat_history import InMemoryChatMessageHistory

history = InMemoryChatMessageHistory()

history.add_user_message(" what is google? ")
history.add_ai_message(" google is tech company ")

history.add_user_message(" where is it located ")

print(history.messages)

