from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.memory import ConversationBufferMemory

# 1. Create memory
memory = ConversationBufferMemory(return_messages=True)

# 2. Create prompt with memory placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# 3. Create model and parser
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

parser = StrOutputParser()

# 4. Create modern runnable chain
chain = prompt | llm | parser

# 5. Function to run chain with memory
def chat(user_input: str):
    response = chain.invoke({
        "input": user_input,
        "history": memory.chat_memory.messages
    })
    
    memory.save_context(
        {"input": user_input},
        {"output": response}
    )
    
    return response

# 6. Run conversation
print(chat("My name is Ravi"))
print(chat("What is my name?"))
