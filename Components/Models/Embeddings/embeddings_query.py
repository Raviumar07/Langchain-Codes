from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings_model=OpenAIEmbeddings(model="text-embedding-3-small",chunk_size=200,chunk_overlap=20)

vector=embeddings_model.embed_query("What is machine learning?")
print(str(vector))