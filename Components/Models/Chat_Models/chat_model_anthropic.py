from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

chat_model=ChatAnthropic(
    model="claude-3",
    temperature=0.7,
    max_tokens=1024
)

response=chat_model.invoke("Explain machine learning in 2 lines")
print(response.content)