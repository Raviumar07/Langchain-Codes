from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-2-7b-chat-hf",
    task="text-generation"
)

chat_model=ChatHuggingFace(llm=llm)

response=chat_model.invoke("Explain machine learning in 2 lines")
print(response.content)