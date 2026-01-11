from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

chat_model=ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

prompt=ChatPromptTemplate.from_messages(
    [
        {"system": "You are a helpful assistant."},
        {"human":"Explain machine learning in 2 lines"}
    ]
)


response=chat_model.invoke(prompt)
print(response.content)