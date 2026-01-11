from langchain_openai.chat_models import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

chat_model = ChatOpenAI(
    model="gpt-4o",
    temperature=0.7
)

response = chat_model.invoke("Explain machine learning in 2 lines")
print(response.content)
