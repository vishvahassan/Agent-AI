from langgraph.checkpoint.memory import InMemorySaver

print(InMemorySaver)
print(type(InMemorySaver))

checkpointer = InMemorySaver()

print(checkpointer)
print(type(checkpointer))