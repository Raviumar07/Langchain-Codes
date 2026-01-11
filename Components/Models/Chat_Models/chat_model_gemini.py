from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

chat_model = GoogleGenerativeAI(
    model="gemini-1.5-pro",
    temperature=0.7,
    max_tokens=1024
)

response=chat_model.invoke("Explain machine learning in 2 lines")
print(response.content)
