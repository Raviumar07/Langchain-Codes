from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.memory import ConversationSummaryMemory
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Prompt with dynamic history
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Base runnable
chain = prompt | llm

# Summary memory store (per session)
def get_memory(session_id: str):
    return ConversationSummaryMemory(
        llm=llm,
        return_messages=True
    )

# Runnable with message history
chat_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history=get_memory,
    input_messages_key="input",
    history_messages_key="history"
)

# ---- Conversation ----
config = {"configurable": {"session_id": "user_1"}}

print(chat_with_memory.invoke(
    {"input": "Hi, my name is Ravi."},
    config=config
).content)

print(chat_with_memory.invoke(
    {"input": "I am a software developer working with Python and GenAI."},
    config=config
).content)

print(chat_with_memory.invoke(
    {"input": "I have 5 years of experience."},
    config=config
).content)
