from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv


load_dotenv()

chat_model=ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

prompt=ChatPromptTemplate.from_messages(
    [
        {"system":"You are an helpful AI Assistant."},
        {"user": MessagesPlaceholder(variable_name="chat_history")},
        {"human":"{question}"}
    ]
)


response=chat_model.invoke(
    prompt.format_messages(
        chat_history=[
            ("human", "What is machine learning?"),
            ("ai", "Machine learning allows systems to learn from data.")
        ],
        question="Explain it in one line"
    )
)

print(response.content)