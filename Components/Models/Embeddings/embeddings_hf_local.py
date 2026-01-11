from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings=HuggingFaceEmbeddings(
    model_name="bert-base-uncased",
    chunk_size=200,
    chunk_overlap=20
)

vector=embeddings.embed_query("What is machine learning?")
print(str(vector))