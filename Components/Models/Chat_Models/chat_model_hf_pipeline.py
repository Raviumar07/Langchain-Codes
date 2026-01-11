from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFacePipeline(
    repo_id="meta-llama/Llama-2-7b-chat-hf",
    task="text-generation",
    pipeline_kwargs={
        "temperature":0.7,
        "max_new_tokens":1024
    }
)

chat_model=ChatHuggingFace(llm=llm)
response=chat_model.invoke("Explain machine learning in 2 lines")
print(response.content)