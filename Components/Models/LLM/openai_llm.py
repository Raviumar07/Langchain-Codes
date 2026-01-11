from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

llm=OpenAI(
    model="text-davinci-003",
    temperature=0.7
)

response=llm.invoke("Explain machine learning in 2 lines")
print(response)