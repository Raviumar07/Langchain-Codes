from langchain_community.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

memory = ConversationBufferMemory(
    k=2,
    return_messages=True
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}")
])

llm = ChatOpenAI(model="gpt-4o-mini")

chain = prompt | llm | StrOutputParser()

# First turn
response1 = chain.invoke({
    "input": "My name is Ravi",
    "history": memory.chat_memory.messages
})
memory.save_context({"input": "My name is Ravi"}, {"output": response1})

# Second turn
response2 = chain.invoke({
    "input": "What is my name?",
    "history": memory.chat_memory.messages
})
print(response2)
